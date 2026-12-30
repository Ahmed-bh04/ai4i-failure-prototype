"""Create, watch and delete the SageMaker resources of this project. All AWS calls use boto3.

Only names that start with ai4i-xgb-v1-0-0- are ever deleted.
The auto-delete command is a safety net: it removes one endpoint after a delay.
  python src/deploy.py auto-delete --endpoint <name> --region <region> --minutes 60
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PREFIX = "ai4i-xgb-v1-0-0-"
BAHRAIN = timezone(timedelta(hours=3))


def now():
    return datetime.now(BAHRAIN)


def stamp():
    return now().strftime("%Y-%m-%d %H:%M:%S")


def new_name():
    return PREFIX + now().strftime("%H%M%S")


def redact(text):
    """Hide account numbers and role names before anything is printed."""
    text = re.sub(r"arn:aws:iam::\d{12}:role/\S+", "<role>", str(text))
    return re.sub(r"\b\d{12}\b", "<account>", text)


def image_uri(region, version):
    """Look up the built-in XGBoost container. The import path depends on the SageMaker SDK version."""
    try:
        from sagemaker import image_uris
    except ImportError:
        from sagemaker.core import image_uris
    return image_uris.retrieve("xgboost", region, version)


def execution_role():
    try:
        from sagemaker import get_execution_role
    except ImportError:
        from sagemaker.core.helper.session_helper import get_execution_role
    return get_execution_role()


def save_description(description, path, **extra):
    description = {k: v for k, v in description.items() if k != "ResponseMetadata"}
    Path(path).write_text(json.dumps(description | extra, indent=2, default=str) + "\n", encoding="utf-8")


# ---------- endpoint ----------
def create_endpoint(sm, name, role, image, model_uri, instance_type):
    """Model (container + saved file), then configuration (instance), then endpoint."""
    sm.create_model(ModelName=name, ExecutionRoleArn=role,
                    PrimaryContainer={"Image": image, "ModelDataUrl": model_uri})
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[{
        "VariantName": "AllTraffic", "ModelName": name, "InstanceType": instance_type, "InitialInstanceCount": 1}])
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name)


def wait_for_endpoint(sm, name, poll=15, limit_minutes=20):
    start, last = time.time(), None
    while time.time() - start < limit_minutes * 60:
        d = sm.describe_endpoint(EndpointName=name)
        if d["EndpointStatus"] != last:
            last = d["EndpointStatus"]
            print(stamp(), last, flush=True)
        if last == "InService":
            return d
        if last == "Failed":
            raise RuntimeError(redact(d.get("FailureReason", "no reason given")))
        time.sleep(poll)
    raise TimeoutError(f"{name} was not InService after {limit_minutes} minutes")


def project_resources(sm):
    """Names of this project's endpoints, configurations and models that still exist."""
    return {
        "endpoints": [e["EndpointName"] for e in sm.list_endpoints(NameContains="ai4i-xgb", MaxResults=100)["Endpoints"]],
        "endpoint_configurations": [e["EndpointConfigName"] for e in
                                    sm.list_endpoint_configs(NameContains="ai4i-xgb", MaxResults=100)["EndpointConfigs"]],
        "models": [m["ModelName"] for m in sm.list_models(NameContains="ai4i-xgb", MaxResults=100)["Models"]],
    }


def delete_deployment(sm, name, log_path, poll=10):
    """Delete endpoint, configuration and model, in this order, and log each result."""
    if not name.startswith(PREFIX):
        raise ValueError(f"{name} does not belong to this project")

    def log(line):
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    sm.delete_endpoint(EndpointName=name)
    log(f"{stamp()} delete requested: endpoint {name}")
    for _ in range(60):
        if name not in project_resources(sm)["endpoints"]:
            break
        time.sleep(poll)
    else:
        raise TimeoutError("the endpoint is still listed")
    log(f"{stamp()} endpoint gone: {name}")
    sm.delete_endpoint_config(EndpointConfigName=name)
    log(f"{stamp()} deleted: endpoint configuration {name}")
    sm.delete_model(ModelName=name)
    log(f"{stamp()} deleted: model {name}")
    left = project_resources(sm)
    log(f"{stamp()} still listed for ai4i-xgb: {json.dumps(left)}")
    return left


# ---------- safety timer ----------
def start_timer(name, region, minutes=60, log_path="auto_delete.log"):
    """Start a separate process that deletes only this endpoint after the delay. Returns its process ID."""
    with open(log_path, "a") as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "auto-delete", "--endpoint", name, "--region", region,
             "--minutes", str(minutes)], stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(1)
    if process.poll() is not None:
        raise RuntimeError("the safety timer did not start")
    print(f"{stamp()} safety timer running: {name} is deleted in {minutes} minutes (process {process.pid})")
    return process.pid


def stop_timer(pid):
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"{stamp()} safety timer stopped (process {pid})")
    except (ProcessLookupError, OSError):
        print(f"{stamp()} safety timer had already ended (process {pid})")


def auto_delete(name, region, minutes, make_client=None):
    if not name.startswith(PREFIX):
        raise ValueError(f"{name} does not belong to this project")
    print(f"{stamp()} waiting {minutes} minutes before deleting {name}", flush=True)
    time.sleep(minutes * 60)
    if make_client is None:
        import boto3
        make_client = lambda: boto3.client("sagemaker", region_name=region)
    make_client().delete_endpoint(EndpointName=name)
    print(f"{stamp()} timer deleted endpoint {name}", flush=True)


# ---------- fallback ----------
def batch_transform(sm, name, model_name, input_uri, output_uri, instance_type):
    """Used only if an endpoint is not possible. record_id is column 0 and is not sent to the model."""
    sm.create_transform_job(
        TransformJobName=name, ModelName=model_name, BatchStrategy="MultiRecord",
        TransformInput={"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_uri}},
                        "ContentType": "text/csv", "SplitType": "Line"},
        TransformOutput={"S3OutputPath": output_uri, "Accept": "text/csv", "AssembleWith": "Line"},
        TransformResources={"InstanceType": instance_type, "InstanceCount": 1},
        DataProcessing={"InputFilter": "$[1:]", "JoinSource": "Input", "OutputFilter": "$[0,-1]"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["auto-delete"])
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--minutes", type=float, default=60)
    args = parser.parse_args()
    auto_delete(args.endpoint, args.region, args.minutes)
