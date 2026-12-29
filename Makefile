.PHONY: data score report test
data:
	sh scripts/download.sh
score:
	for j in llama qwen mistral; do uv run --extra judge python -m judge_audit.judge $$j || exit 1; done
report:
	uv run python -m judge_audit.report
test:
	uv run ruff check .
	uv run pytest -q
