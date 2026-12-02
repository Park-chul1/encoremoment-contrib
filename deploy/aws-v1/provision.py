"""Create or reuse the Encore V1 trial stack in Seoul."""
import json
import os
from pathlib import Path
import subprocess
import sys


STACK = "encore-v1"
GPU = "g4dn.xlarge"
REGION = "ap-northeast-2"
TEMPLATE = Path(__file__).with_name("stack.yaml").resolve()


def aws(*args):
    result = subprocess.check_output(["aws", "--region", REGION, *args, "--output", "json", "--no-cli-pager"], text=True)
    return json.loads(result) if result.strip() else None


def select_subnets(subnets, tables, zones):
    routes = {}
    for table in tables:
        for association in table["Associations"]:
            key = "main" if association.get("Main") else association.get("SubnetId")
            if key:
                routes[key] = table["Routes"]

    def is_public(subnet):
        table = routes.get(subnet["SubnetId"], routes.get("main", []))
        return any(r.get("DestinationCidrBlock") == "0.0.0.0/0"
                   and r.get("GatewayId", "").startswith("igw-") and r["State"] == "active" for r in table)

    available = sorted((s for s in subnets if s["State"] == "available" and s["AvailableIpAddressCount"] >= 2),
                       key=lambda s: s["SubnetId"])
    node = next((s for s in available if s["AvailabilityZone"] in zones and is_public(s)), None)
    if node is None:
        raise ValueError(f"No subnet offers {GPU} with an active Internet Gateway route")
    db = {}
    for subnet in sorted(available, key=is_public):
        db.setdefault(subnet["AvailabilityZone"], subnet["SubnetId"])
    if len(db) < 2:
        raise ValueError("RDS needs subnets in two availability zones in this VPC")
    return node["SubnetId"], list(db.values())


def create():
    vpc = os.environ.get("ENCORE_VPC_ID")
    if not vpc:
        defaults = aws("ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true")["Vpcs"]
        if len(defaults) != 1:
            raise ValueError("Set ENCORE_VPC_ID to the project VPC")
        vpc = defaults[0]["VpcId"]
    scope = ["--filters", f"Name=vpc-id,Values={vpc}"]
    subnets = aws("ec2", "describe-subnets", *scope)["Subnets"]
    routes = aws("ec2", "describe-route-tables", *scope)["RouteTables"]
    offers = aws("ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                 "--filters", f"Name=instance-type,Values={GPU}")["InstanceTypeOfferings"]
    node, database = select_subnets(subnets, routes, {row["Location"] for row in offers})
    ami = aws("ssm", "get-parameter", "--name",
              "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id")["Parameter"]["Value"]
    values = {"GpuType": GPU, "GpuAmi": ami, "Vpc": vpc, "NodeSubnet": node, "DatabaseSubnets": ",".join(database)}
    print(f"Creating {STACK} in {REGION}, VPC {vpc}: one {GPU} and one private db.t4g.micro", flush=True)
    aws("cloudformation", "create-stack", "--stack-name", STACK, "--template-body", f"file://{TEMPLATE}",
        "--capabilities", "CAPABILITY_IAM", "--tags", "Key=Project,Value=EncoreMoment",
        "--parameters", json.dumps([{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()]))


def main():
    aws("cloudformation", "validate-template", "--template-body", f"file://{TEMPLATE}")
    stacks = aws("cloudformation", "list-stacks", "--query",
                 "StackSummaries[?StackName=='encore-v1' && StackStatus!='DELETE_COMPLETE']")
    if stacks:
        stack = aws("cloudformation", "describe-stacks", "--stack-name", STACK)["Stacks"][0]
        if stack.get("Description") != "Encore V1 single GPU Kubernetes trial with private RDS PostgreSQL":
            raise ValueError(f"{STACK} belongs to a different deployment")
        status = stack["StackStatus"]
        if status in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
            print(f"Reusing {STACK} ({status})", flush=True)
            return
        if status != "CREATE_IN_PROGRESS":
            raise ValueError(f"{STACK} is {status}. Inspect its stack events before retrying.")
    else:
        create()
    try:
        aws("cloudformation", "wait", "stack-create-complete", "--stack-name", STACK)
    except subprocess.CalledProcessError:
        failed = aws("cloudformation", "describe-stack-events", "--stack-name", STACK, "--query",
                     "StackEvents[?ResourceStatus=='CREATE_FAILED'].[LogicalResourceId,ResourceStatusReason]")
        for resource, reason in failed:
            print(f"{resource}: {reason}", flush=True)
        raise


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        print(problem, file=sys.stderr)
        raise SystemExit(78)
