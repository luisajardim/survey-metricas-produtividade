# Dashboard · Uso e utilidade percebida de métricas de produtividade

Survey pré-registrado — Medição e Experimentação em Engenharia de Software (PUC Minas, 2º/2026).

O painel lê a **exportação bruta** do Google Forms (`data/respostas_brutas.csv`) e calcula tudo em tempo de execução:
limpeza e descartes, barras divergentes Likert, testes das questões de pesquisa (p-valor, tamanho de efeito, Holm,
margem de erro), alfa de Cronbach, codificação das respostas abertas, metodologia/desvios e evidências da coleta.

## Rodar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Suba esta pasta para um repositório público no GitHub.
2. Em https://share.streamlit.io → **Create app** → escolha o repositório, branch `main`, arquivo `app.py`.
3. Clique em **Deploy**.

## Arquivos
- `app.py` — o dashboard
- `data/respostas_brutas.csv` — exportação bruta do Forms (sem dados pessoais)
- `data/codificacao_abertas.csv` — códigos atribuídos às respostas abertas (P14 e P6a), ligados pelo carimbo de data/hora
