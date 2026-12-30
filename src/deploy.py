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

from botocore.exceptions import ClientError

PREFIX = "ai4i-xgb-v1-0-0-"
BAHRAIN = timezone(timedelta(hours=3))


def now():
    return datetime.now(BAHRAIN)


def stamp():
    return now().strftime("%Y-%m-%d %H:%M:%S")


def new_name():
    return PREFIX + now().strftime("%H%M%S")


def redact(text):
    """Hide account numbers, role names and bucket names before anything is printed or saved."""
    text = re.sub(r"arn:aws:(iam|sts)::\d{12}:(role|assumed-role)/[\w+=,.@/-]+", "<role>", str(text))
    text = re.sub(r"s3://[a-z0-9.-]+", "s3://<bucket>", text)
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
    Path(path).write_text(redact(json.dumps(description | extra, indent=2, default=str)) + "\n", encoding="utf-8")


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


def is_denied(error):
    return error.response["Error"]["Code"] == "AccessDeniedException"


def exists(describe, **name):
    """Ask for one resource by name. Some lab roles may not list resources, but they may describe them."""
    try:
        describe(**name)
        return True
    except ClientError as error:
        if "could not find" in error.response["Error"]["Message"].lower():
            return False
        raise


def project_resources(sm, names):
    """Which of these names still exist as an endpoint, an endpoint configuration or a model."""
    return {
        "endpoints": [n for n in names if exists(sm.describe_endpoint, EndpointName=n)],
        "endpoint_configurations": [n for n in names if exists(sm.describe_endpoint_config, EndpointConfigName=n)],
        "models": [n for n in names if exists(sm.describe_model, ModelName=n)],
    }


def write_log(line, log_path):
    line = f"{stamp()} {line}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check_cleanup(sm, names, log_path):
    left = project_resources(sm, names)
    write_log(f"checked by name {', '.join(names)}. Still there: {json.dumps(left)}", log_path)
    return left


def delete_deployment(sm, name, log_path, poll=10):
    """Delete endpoint, configuration and model, in this order, and log each result."""
    if not name.startswith(PREFIX):
        raise ValueError(f"{name} does not belong to this project")
    sm.delete_endpoint(EndpointName=name)
    write_log(f"delete requested: endpoint {name}", log_path)
    for _ in range(60):
        if not exists(sm.describe_endpoint, EndpointName=name):
            break
        time.sleep(poll)
    else:
        raise TimeoutError("the endpoint still exists")
    write_log(f"endpoint gone: {name}", log_path)
    sm.delete_endpoint_config(EndpointConfigName=name)
    write_log(f"deleted: endpoint configuration {name}", log_path)
    try:
        sm.delete_model(ModelName=name)
        write_log(f"deleted: model {name}", log_path)
    except ClientError as error:
        if not is_denied(error):
            raise
        write_log(f"model {name} not deleted: this role may not delete models. No instance is behind it. "
                  "Delete it in the SageMaker console", log_path)
    return check_cleanup(sm, [name], log_path)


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
