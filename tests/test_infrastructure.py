from aws_cdk import App
from aws_cdk.assertions import Template

from infrastructure.stack import XgApiStack


def test_public_prediction_api_and_container_packaging(tmp_path):
    app = App(outdir=str(tmp_path))
    stack = XgApiStack(app, "TestXgApi")
    template = Template.from_stack(stack)
    template.resource_count_is("AWS::Lambda::Function", 1)
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "PackageType": "Image",
            "Architectures": ["x86_64"],
            "MemorySize": 2048,
            "Timeout": 28,
        },
    )
    template.resource_count_is("AWS::ApiGatewayV2::Route", 1)
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Route",
        {"RouteKey": "POST /predict", "AuthorizationType": "NONE"},
    )
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Integration",
        {
            "IntegrationType": "AWS_PROXY",
            "PayloadFormatVersion": "2.0",
            "TimeoutInMillis": 29000,
        },
    )
    template.has_resource_properties(
        "AWS::Lambda::Permission",
        {"Action": "lambda:InvokeFunction", "Principal": "apigateway.amazonaws.com"},
    )
    app.synth()
    asset = next(
        path
        for path in tmp_path.glob("asset.*")
        if path.is_dir() and (path / "Dockerfile").exists()
    )
    for required in (
        ("Dockerfile",),
        ("requirements.txt",),
        ("lambda_src", "__init__.py"),
        ("lambda_src", "handler.py"),
        ("lambda_src", "model.py"),
        ("data", "xg_model.csv"),
    ):
        assert asset.joinpath(*required).is_file()
    for excluded in ("Model.ipynb", ".venv", "node_modules", "tests", "cdk.out"):
        assert not (asset / excluded).exists()
