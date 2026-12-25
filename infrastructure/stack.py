from pathlib import Path

from aws_cdk import CfnOutput, Duration, IgnoreMode, RemovalPolicy, Stack
from aws_cdk import aws_apigatewayv2 as apigateway
from aws_cdk import aws_apigatewayv2_integrations as integrations
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from constructs import Construct

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class XgApiStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        log_group = logs.LogGroup(
            self,
            "PredictionLogs",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        function = lambda_.DockerImageFunction(
            self,
            "PredictionFunction",
            code=lambda_.DockerImageCode.from_image_asset(
                str(PROJECT_ROOT),
                platform=ecr_assets.Platform.LINUX_AMD64,
                ignore_mode=IgnoreMode.DOCKER,
            ),
            architecture=lambda_.Architecture.X86_64,
            memory_size=2048,
            timeout=Duration.seconds(28),
            log_group=log_group,
            description="Train the xG model once per execution environment and predict shots.",
        )
        api = apigateway.HttpApi(
            self,
            "PredictionApi",
            description="Public expected-goals prediction API",
        )
        api.add_routes(
            path="/predict",
            methods=[apigateway.HttpMethod.POST],
            integration=integrations.HttpLambdaIntegration(
                "PredictionIntegration",
                function,
                payload_format_version=apigateway.PayloadFormatVersion.VERSION_2_0,
                timeout=Duration.seconds(29),
            ),
        )

        CfnOutput(self, "PredictionUrl", value=f"{api.api_endpoint}/predict")
        CfnOutput(self, "FunctionName", value=function.function_name)
