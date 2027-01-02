"""Filtered document search on a PostgreSQL database with pgvector."""

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, List, Optional

import pytest

from feast import Entity, FeatureView, Field, RepoConfig
from feast.filter_models import ComparisonFilter, CompoundFilter
from feast.infra.online_stores.postgres_online_store.postgres import (
    PostgreSQLOnlineStore,
)
from feast.protos.feast.types.EntityKey_pb2 import EntityKey as EntityKeyProto
from feast.protos.feast.types.Value_pb2 import FloatList
from feast.protos.feast.types.Value_pb2 import Value as ValueProto
from feast.types import Array, Float32, Int64, String
from feast.value_type import ValueType
from tests.universal.feature_repos.universal.online_store.postgres import (
    PGVectorOnlineStoreCreator,
)

pytestmark = pytest.mark.skipif(
    not shutil.which("docker"), reason="Docker not available"
)

ITEM = Entity(name="item", join_keys=["item_id"], value_type=ValueType.INT64)
ITEMS = FeatureView(
    name="items",
    entities=[ITEM],
    ttl=timedelta(days=1),
    schema=[
        Field(name="item_id", dtype=Int64),
        Field(
            name="embedding", dtype=Array(Float32), vector_index=True, vector_length=2
        ),
        Field(name="text", dtype=String),
        Field(name="category", dtype=String),
    ],
)
TOP_K = 2
# Items 0-3 are the best matches for every search below, but only 4-6 are "wanted".
WANTED = ComparisonFilter(type="eq", key="category", value="wanted")


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RepoConfig]:
    creator = PGVectorOnlineStoreCreator("vector_search")
    try:
        config = RepoConfig(
            project="vector_search",
            provider="local",
            registry=str(Path(tmp_path_factory.mktemp("registry")) / "registry.pb"),
            online_store=creator.create_online_store(),
            entity_key_serialization_version=3,
        )
        store = PostgreSQLOnlineStore()
        store.update(config, [], [ITEMS], [], [], partial=False)
        now = datetime.now(timezone.utc)
        rows = []
        for i in range(7):
            key = EntityKeyProto(
                join_keys=["item_id"], entity_values=[ValueProto(int64_val=i)]
            )
            text = "apple apple apple" if i < 4 else "apple " + "filler " * i
            values = {
                "embedding": ValueProto(float_list_val=FloatList(val=[float(i), 0.0])),
                "text": ValueProto(string_val=text),
                "category": ValueProto(string_val="other" if i < 4 else "wanted"),
            }
            rows.append((key, values, now, None))
        store.online_write_batch(config, ITEMS, rows, None)
        yield config
    finally:
        creator.teardown()


def _search(
    config: RepoConfig,
    embedding: Optional[List[float]],
    query_string: Optional[str],
    filters: ComparisonFilter | CompoundFilter | None,
) -> List[int]:
    results = PostgreSQLOnlineStore().retrieve_online_documents_v2(
        config,
        ITEMS,
        requested_features=["embedding", "text", "category"],
        embedding=embedding,
        top_k=TOP_K,
        distance_metric="L2",
        query_string=query_string,
        filters=filters,
    )
    return [key.entity_values[0].int64_val for _, key, _ in results if key]


@pytest.mark.parametrize(
    "embedding, query_string",
    [([0.0, 0.0], None), (None, "apple"), ([0.0, 0.0], "apple")],
    ids=["vector", "text", "hybrid"],
)
def test_filter_applies_before_top_k(
    config: RepoConfig, embedding: Optional[List[float]], query_string: Optional[str]
) -> None:
    found = _search(config, embedding, query_string, WANTED)
    assert len(found) == TOP_K
    assert set(found) <= {4, 5, 6}


def test_vector_search_returns_the_nearest_matches(config: RepoConfig) -> None:
    assert _search(config, [0.0, 0.0], None, WANTED) == [4, 5]
    assert _search(config, [0.0, 0.0], None, None) == [0, 1]


def test_filter_without_conditions_matches_everything(config: RepoConfig) -> None:
    no_conditions = CompoundFilter(type="and", filters=[])
    assert _search(config, [0.0, 0.0], None, no_conditions) == [0, 1]
