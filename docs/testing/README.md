# Testing

Run from the project root after activating the environment.

```bash
sh scripts/check_project.sh
python -m pytest
sh scripts/check_install.sh
```

The first command checks required files and Python compilation. Pytest covers validation, cleaning, training splits, scoring, retention rules, SHAP, authentication, rate limiting and dashboard uploads. Tests use small examples and do not require trained project models.

The installation check uses a temporary copy of the source with the active Python environment. It generates 300 fictional rows, runs all six pipeline stages, checks API access and prediction consistency, then exercises the dashboard overview and individual prediction form. Temporary outputs are removed on exit.

GitHub Actions is configured to run the tests and the [Docker check](../deployment/README.md) on pushes and pull requests to main. Verify the result in the Actions tab after pushing.
