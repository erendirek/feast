"""BigQuery and GCS round trips against a LocalCloud container.

Bigtable and Datastore are tested on Google's own emulators, by the `test-emulated` task.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import pytest
import requests
from google.cloud import bigquery, storage
from testcontainers.core.container import DockerContainer

from feast.infra.offline_stores.bigquery import (
    BigQueryOfflineStoreConfig,
    _get_bigquery_client,
)
from feast.infra.offline_stores.bigquery_source import BigQuerySource
from feast.infra.online_stores.bigtable import BigtableOnlineStoreConfig
from feast.infra.registry.gcs import GCSRegistryStore
from feast.protos.feast.core.Registry_pb2 import Registry as RegistryProto
from feast.repo_config import RegistryConfig, RepoConfig

IMAGE = (
    "agentcloud/localcloud:ci"
    "@sha256:65130fb69c4d7c80d5d5f27a4b8ce33377897836a71cd3f7c57ffc664bb3caf8"
)
PROJECT = "localcloud-ci"
GATEWAY_PORT = 5380
GCS_PORT = 5382
BIGQUERY_PORT = 5388

pytestmark = pytest.mark.skipif(
    not shutil.which("docker"), reason="Docker not available"
)


def _wait_until_ready(url: str, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{url}/readiness", timeout=5).json()["ready"] is True:
                return
        except (requests.RequestException, ValueError, KeyError):
            pass
        time.sleep(1)
    raise TimeoutError(f"LocalCloud was not ready within {timeout} seconds")


@pytest.fixture(scope="module", autouse=True)
def localcloud() -> Iterator[None]:
    container = (
        DockerContainer(IMAGE)
        .with_env("LOCALCLOUD_SERVICES", "bigquery,gcs")
        .with_env("LOCALCLOUD_PROJECT", PROJECT)
        .with_env("LOCALCLOUD_DOCKER_ACCESS", "false")
        .with_env("LOCALCLOUD_TELEMETRY", "false")
        .with_env("LOCALCLOUD_CONSOLE", "false")
        .with_exposed_ports(GATEWAY_PORT, GCS_PORT, BIGQUERY_PORT)
    )
    with container, pytest.MonkeyPatch.context() as env:

        def url(port: int) -> str:
            return f"http://localhost:{container.get_exposed_port(port)}"

        _wait_until_ready(url(GATEWAY_PORT))
        env.setenv("GOOGLE_CLOUD_PROJECT", PROJECT)
        env.setenv("STORAGE_EMULATOR_HOST", url(GCS_PORT))
        env.setenv("BIGQUERY_EMULATOR_HOST", url(BIGQUERY_PORT))
        yield


def test_gcs_registry_round_trip() -> None:
    client = storage.Client(project=PROJECT)
    bucket = client.create_bucket(f"feast-lc-{uuid4().hex}")
    try:
        store = GCSRegistryStore(
            RegistryConfig(path=f"gs://{bucket.name}/registry.pb"), Path(".")
        )
        original = RegistryProto()
        original.project_metadata.add(project="localcloud", project_uuid="feast")
        store.update_registry_proto(original)
        readback = store.get_registry_proto()
        assert readback.project_metadata[0].project_uuid == "feast"
        assert (
            bucket.blob("registry.pb").download_as_bytes()
            == readback.SerializeToString()
        )
        store.teardown()
    finally:
        bucket.delete(force=True)
        client.close()


def test_bigquery_offline_store_client_round_trip() -> None:
    client = _get_bigquery_client(project=PROJECT)
    dataset = client.create_dataset(f"{PROJECT}.feast_lc_{uuid4().hex[:12]}")
    try:
        table = client.create_table(
            bigquery.Table(
                dataset.reference.table("messages"),
                schema=[bigquery.SchemaField("message", "STRING")],
            )
        )
        assert client.insert_rows_json(table, [{"message": "hello LocalCloud"}]) == []
        rows = list(
            client.query(
                f"SELECT message FROM `{table.project}.{table.dataset_id}.{table.table_id}`"
            ).result(timeout=30)
        )
        assert [row.message for row in rows] == ["hello LocalCloud"]
        source = BigQuerySource(table=table.full_table_id.replace(":", "."))
        config = RepoConfig(
            registry="/tmp/feast-localcloud-registry.pb",
            project="localcloud",
            provider="gcp",
            online_store=BigtableOnlineStoreConfig(
                instance="unused", project_id=PROJECT
            ),
            offline_store=BigQueryOfflineStoreConfig(
                project_id=PROJECT, dataset=dataset.dataset_id
            ),
        )
        source.validate(config)
        assert source.get_table_column_names_and_types(config) == [
            ("message", "STRING")
        ]
    finally:
        client.delete_dataset(dataset, delete_contents=True)
        client.close()
