# xG prediction API

Python extracted from `Model.ipynb`, deployed with AWS CDK:

```text
POST /predict -> API Gateway HTTP API -> Python Lambda container
                                         |
                                         +-- first valid request: train from bundled CSV
                                         +-- warm requests: reuse the in-memory model
```

Training runs inside the prediction Lambda, not during CDK deployment. There is
no training endpoint, offline training step, S3 model, or serialized model file.
Each new Lambda execution environment trains its own model. Scaling out or
replacing an environment triggers training again; warm requests do not retrain.
`Model.ipynb` and the original dataset are unchanged.

## Files

| File | Purpose |
| --- | --- |
| `lambda_src\model.py` | Notebook preprocessing, training, evaluation, and cached prediction |
| `lambda_src\handler.py` | API Gateway request parsing and JSON responses |
| `infrastructure\stack.py` | Public HTTP API, container Lambda, permissions, and logs |
| `Dockerfile` | Linux-compatible scientific Python dependencies and bundled training data |
| `data\xg_model.csv` | Training dataset bundled into the Lambda image |

The model still excludes own goals, drops `Zone`, fills missing feature values
with zero, calculates distance to `(100, 50)`, and one-hot encodes `period`.
All shot flags are retained, including `DirectFreekick` and `DirectCorner`.
It uses the notebook's 80/20 split with `random_state=42` and
`LogisticRegression(max_iter=1000)`, rather than refitting on the full dataset.
Log loss, ROC AUC, Brier score, and training time are logged once per model
initialization. Plotting and notebook-only inspection cells are omitted.

## Deploy from PowerShell

Prerequisites: Python 3.12, a CDK-supported Node.js version, Docker running with
Linux containers, and AWS credentials plus a default region configured for CDK.
CDK builds and publishes the container image during deployment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
npm ci
npx cdk bootstrap
npx cdk deploy --outputs-file cdk-outputs.json
```

`cdk bootstrap` prepares the selected AWS account and region for CDK assets.
The stack outputs `PredictionUrl` and `FunctionName`. The API is public and
requires no API key or IAM signature, as requested.

## Deploy from macOS (MacBook)

Use Terminal with zsh or bash on an Intel or Apple Silicon Mac. These commands
deploy the API to AWS, not to a server running locally on your Mac.

### Install prerequisites

Install [Homebrew](https://brew.sh/) and follow its printed shell setup
instructions. Install [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/),
choosing the download for your Mac's chip. Open Docker Desktop, wait for its
engine to start, and keep it running during deployment.

```bash
brew install python@3.12 node@24 awscli
export PATH="$(brew --prefix node@24)/bin:$PATH"
docker info
```

Node.js 24 is a CDK-supported LTS version. The `PATH` command makes Homebrew's
versioned Node.js installation available in the current terminal.
`docker info` must succeed before deploying.

### Configure AWS access

Configure a named profile with your AWS credentials and the region where you
want to deploy, such as `us-east-1`. For IAM Identity Center (SSO):

```bash
aws configure sso --profile xg-model
aws sso login --profile xg-model
```

For access-key credentials, use `aws configure --profile xg-model` instead.
With either method, set the profile's default client region, then select the
profile and confirm the AWS account:

```bash
export AWS_PROFILE=xg-model
aws sts get-caller-identity
aws configure get region
```

The selected identity needs permission to bootstrap CDK and deploy the stack's
resources.

### Install dependencies and deploy

If you do not already have a checkout on your Mac:

```bash
git clone https://github.com/mattboentoro/ExpectedGoalsPredictor-CDK.git
cd ExpectedGoalsPredictor-CDK
```

From the repository root (the directory containing `cdk.json`), create a
Mac-local virtual environment; do not reuse a `.venv` copied from Windows:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
npm ci
npx cdk bootstrap
npx cdk deploy --outputs-file cdk-outputs.json
```

Review and approve CDK's deployment prompt. Bootstrapping prepares the selected
account and region; deployment builds and publishes the container and writes
`PredictionUrl` and `FunctionName` to `cdk-outputs.json`.

The stack explicitly builds a `linux/amd64` image for an `x86_64` Lambda.
On Apple Silicon, Docker Desktop supplies the required emulation, so the image
build can be slower than on Intel. No architecture change is needed in the
Dockerfile or CDK stack.

Keep using the same terminal for the prediction example below. In a new
terminal, repeat the Node.js `PATH` and `AWS_PROFILE` exports, return to the
repository root, and run `source .venv/bin/activate`. For later updates, run
the deployment command again.

To remove the application stack, run `npx cdk destroy XgApiStack` with the same
AWS profile and region. This leaves the CDK bootstrap stack and its asset
storage in place.

## Predict a shot

Send one JSON object to `POST /predict`. `x` and `y` are required finite numbers
on the notebook's Opta 0-100 coordinate scale, attacking toward `(100, 50)`.
`period` must be `FirstHalf` or `SecondHalf`.

```json
{
  "x": 80.8,
  "y": 51.6,
  "period": "SecondHalf",
  "bodyPart": "LeftFoot",
  "playType": "RegularPlay",
  "technique": [],
  "chance": [],
  "buildUp": ["Assisted", "IndividualPlay"]
}
```

Shot flags are grouped in the API and expanded into the notebook's original
boolean features inside Lambda. All request field names use lower camelCase;
enum values retain the notebook's casing. Names and choices are case-sensitive.

| Field | Input | Allowed choices |
| --- | --- | --- |
| `bodyPart` | One string | `LeftFoot`, `RightFoot`, `Head`, `OtherBodyPart` |
| `playType` | One string | `RegularPlay`, `FromCorner`, `DirectCorner`, `SetPiece`, `DirectFreekick`, `ThrowinSetPiece`, `Penalty` |
| `technique` | List of strings | `FirstTouch`, `Volley` |
| `chance` | List of strings | `BigChance`, `OneOnOne`, `FastBreak` |
| `buildUp` | List of strings | `Assisted`, `IndividualPlay`, `KeyPass` |

All five groups are optional. Omitted or `null` groups and empty lists leave
flags false unless a normalization rule below enables an implied flag.
List groups allow overlapping features, such as
`"technique": ["FirstTouch", "Volley"]` or
`"chance": ["BigChance", "OneOnOne"]`. Each listed choice sets its named flag.
`"playType": "DirectCorner"` sets both `DirectCorner` and `FromCorner`, matching
how direct corners are recorded in the training data.

`"playType": "ThrowinSetPiece"` sets both `ThrowinSetPiece` and `SetPiece` to
`true`. This applies to request normalization; training retains the CSV's
original flags.

`FastBreak` belongs in `chance`, so it can be combined with a `playType`
such as `RegularPlay` and other chance flags.

When `chance` includes `OneOnOne`, `BigChance` is also set to `true`, preserving
other supplied chance flags. `FastBreak` alone does not imply `BigChance`.

`"playType": "Penalty"` sets `BigChance` to `true`, even if `chance` is omitted,
`null`, or empty, while preserving other supplied chance flags. It also
normalizes `x` and `y` to `(88.5, 50.0)`, the position used by all penalty shots
in the bundled CSV. Both coordinates remain required and must be valid numbers
in the range 0-100 before normalization. Other play types retain the supplied
coordinates.

Only the lower-camelCase grouped format is accepted. Old flat flags such as `"LeftFoot": true`
are rejected, including when mixed with grouped fields. Do not send `is_goal`,
`OwnGoal`, `Zone`, `ShotDistance`, or pre-encoded period columns. Unknown fields,
invalid coordinates, invalid choices or group types, and unsupported periods
return HTTP 400. Internal prediction/training errors return HTTP 500.
A successful response contains `goalProbability`, a number between 0 and 1.

From PowerShell:

```powershell
$outputs = Get-Content .\cdk-outputs.json -Raw | ConvertFrom-Json
$url = $outputs.XgApiStack.PredictionUrl
Invoke-RestMethod -Method Post -Uri $url -ContentType "application/json" `
    -Body (Get-Content .\examples\shot.json -Raw)
```

From macOS Terminal, with the virtual environment active and the repository
root as the current directory:

```bash
url="$(python -c 'import json; print(json.load(open("cdk-outputs.json"))["XgApiStack"]["PredictionUrl"])')"
curl --fail-with-body --request POST "$url" \
    --header "Content-Type: application/json" \
    --data-binary @examples/shot.json
```

The Lambda has 2 GB of memory and a 28-second timeout. The HTTP API integration
allows 29 seconds, including training on the first request. Larger datasets may
outgrow this cold-start training approach; increasing the Lambda timeout alone
does not increase the HTTP API's 30-second maximum.

To update the model, replace the CSV with data using the same schema and deploy
again. The changed image replaces the Lambda environments; their first valid
requests train using the updated data.

### Test directly in the Lambda console

In the Lambda console's **Test** tab, paste the contents of
`examples/lambda-event.json`. This simulates the API Gateway event: `body`
contains the shot as a JSON-encoded string, not as a nested JSON object.

The raw `examples/shot.json` payload is for HTTP requests to `POST /predict`.
Pasting it directly into the Lambda console returns HTTP 400 with
`A JSON request body is required.` because the event has no `body` field.

## Development

With the virtual environment active, these commands work in both PowerShell
and macOS Terminal:

```text
python -m pytest -q
npx cdk synth --quiet
```

The tests exercise the Lambda code locally, including training for parity with
the notebook. They do not produce a deployment model artifact. CDK synthesis
does not build the Docker image or deploy AWS resources.
