import os
import socket

import pytest
from hypothesis import HealthCheck, settings

# "ci" replays the same examples every run; "dev" explores new ones
_slow_ok = {"deadline": None, "suppress_health_check": [HealthCheck.too_slow]}
settings.register_profile("dev", **_slow_ok)
settings.register_profile("ci", derandomize=True, **_slow_ok)
settings.load_profile(
    os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev")
)

_BUCKET = "test-topozarr"
_KEYS = {"aws_access_key_id": "test", "aws_secret_access_key": "test"}


@pytest.fixture(scope="session")
def moto_s3_server():
    pytest.importorskip("moto")
    from moto.server import ThreadedMotoServer

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    server = ThreadedMotoServer(port=port)
    server.start()
    yield f"http://127.0.0.1:{port}"
    server.stop()


@pytest.fixture
def s3_store(moto_s3_server):
    """A zarr store on a fake S3 endpoint, through obstore."""
    import boto3
    from obstore.store import S3Store
    from zarr.storage import ObjectStore

    boto3.client(
        "s3", endpoint_url=moto_s3_server, region_name="us-east-1", **_KEYS
    ).create_bucket(Bucket=_BUCKET)
    # allow_http is a client option; obstore 0.10's config getter panics on
    # non-aws keys mixed into config
    return ObjectStore(
        S3Store(
            _BUCKET,
            config={"endpoint": moto_s3_server, "aws_region": "us-east-1", **_KEYS},
            client_options={"allow_http": True},
        )
    )
