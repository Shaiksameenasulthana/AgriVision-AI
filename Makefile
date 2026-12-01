.PHONY: install train train-cnn api test evaluate
install:
	python -m pip install -r requirements.txt
train:
	python -m agrivision.ml.train --model mobilenetv2 --epochs 15 --batch-size 16
train-cnn:
	python -m agrivision.ml.train --model custom --epochs 25 --batch-size 16
api:
	uvicorn agrivision.api.main:app --reload
test:
	pytest -q
evaluate:
	python -m agrivision.ml.evaluate
