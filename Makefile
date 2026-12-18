.PHONY: install test demo demo-llm app clean
install:
	pip install -e ".[dev]"
test:
	pytest -q
demo:            ## offline: no model needed
	python -m evalpipe demo
demo-llm:        ## real open-source LLMs via Ollama (see docker-compose.yml)
	BACKEND=ollama python -m evalpipe demo
clean:
	rm -f eval.duckdb
app:             ## interactive web app at http://localhost:8501
	streamlit run app.py
