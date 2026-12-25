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
| `playType` | One string | `RegularPlay`, `FromCorner`, `DirectCorner`, `SetPiece`, `DirectFreekick`, `ThrowinSetPiece`, `Penalty`, `FastBreak` |
| `technique` | List of strings | `FirstTouch`, `Volley` |
| `chance` | List of strings | `BigChance`, `OneOnOne` |
| `buildUp` | List of strings | `Assisted`, `IndividualPlay`, `KeyPass` |

All five groups are optional. Omitted or `null` groups leave their flags false;
empty lists do the same. List groups allow overlapping features, such as
`"technique": ["FirstTouch", "Volley"]` or
`"chance": ["BigChance", "OneOnOne"]`. Each listed choice sets its named flag.
`"playType": "DirectCorner"` sets both `DirectCorner` and `FromCorner`, matching
how direct corners are recorded in the training data.

Only the lower-camelCase grouped format is accepted. Old flat flags such as `"LeftFoot": true`
are rejected, including when mixed with grouped fields. Do not send `is_goal`,
`OwnGoal`, `Zone`, `ShotDistance`, or pre-encoded period columns. Unknown fields,
invalid coordinates, invalid choices or group types, and unsupported periods
return HTTP 400. Internal prediction/training errors return HTTP 500.
A successful response contains `goal_probability`, a number between 0 and 1.

```powershell
$outputs = Get-Content .\cdk-outputs.json -Raw | ConvertFrom-Json
$url = $outputs.XgApiStack.PredictionUrl
Invoke-RestMethod -Method Post -Uri $url -ContentType "application/json" `
    -Body (Get-Content .\examples\shot.json -Raw)
```

The Lambda has 2 GB of memory and a 28-second timeout. The HTTP API integration
allows 29 seconds, including training on the first request. Larger datasets may
outgrow this cold-start training approach; increasing the Lambda timeout alone
does not increase the HTTP API's 30-second maximum.

To update the model, replace the CSV with data using the same schema and deploy
again. The changed image replaces the Lambda environments; their first valid
requests train using the updated data.

## Development

With the virtual environment active:

```powershell
python -m pytest -q
npx cdk synth --quiet
```

The tests exercise the Lambda code locally, including training for parity with
the notebook. They do not produce a deployment model artifact. CDK synthesis
does not build the Docker image or deploy AWS resources.
