from aws_cdk import App

from infrastructure.stack import XgApiStack

app = App()
XgApiStack(app, "XgApiStack")
app.synth()
