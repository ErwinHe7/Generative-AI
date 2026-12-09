.PHONY: data train eval test serve docker-build docker-up smoke

data:            ## download and clean the labeled archive
	python scripts/prepare_data.py

train:           ## LoRA fine-tune (GPU recommended; see notebooks/train_on_colab.ipynb)
	python scripts/train_lora.py

eval:            ## compare all methods on the held-out test set
	python scripts/evaluate.py

test:            ## end-to-end tests with a tiny offline model (no downloads)
	python -m pytest -q

serve:           ## run the API locally on port 8000
	uvicorn app.main:app --host 0.0.0.0 --port 8000

docker-build:
	docker compose build

docker-up:
	docker compose up --build

smoke:           ## query every endpoint of a running server
	python scripts/smoke_test.py
