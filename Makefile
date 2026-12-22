.PHONY: install lint format test train api ui
install:
	python -m pip install -r requirements.txt
lint:
	ruff check src tests
format:
	black src tests ui
test:
	pytest
train:
	PYTHONPATH=src python -m churnops.train
api:
	PYTHONPATH=src uvicorn churnops.serve.app:app --host 0.0.0.0 --port 8000
ui:
	streamlit run ui/streamlit_app.py
