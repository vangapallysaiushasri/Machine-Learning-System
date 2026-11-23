# Failure Prediction AI — Startup & Project Risk Analyzer

This repository contains a Streamlit frontend and a FastAPI backend. The backend stores projects and analyses in SQLite by default; set `DATABASE_URL` to use PostgreSQL instead.

## Run locally on Windows

1. Install Python 3.10 or newer.
2. From the repository folder, create an environment and install the project dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Optional: copy `Fast-api/.env.example` to `Fast-api/.env` and set `GEMINI_API_KEY` to enable Gemini powered market analysis, SWOT, and recommendations. Without a key, market analysis, SWOT, and recommendations return clearly labeled local demo drafts based only on submitted details; project submission and the risk indicator also work without a key.
4. In the first terminal, start the API:

   ```powershell
   cd Fast-api
   python -m uvicorn main:app --reload
   ```

5. In a second terminal, from the repository folder, start the frontend:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app.py
   ```

The frontend uses `http://localhost:8000` by default. Set `API_URL` if the backend runs elsewhere. The FastAPI docs are at `http://localhost:8000/docs`.

## Features

- Submit and list startup or project ideas.
- Generate market and competitor analysis, SWOT analysis, and prioritized recommendations with Gemini.
- Review a transparent startup risk indicator based on project completeness and available market/SWOT findings.
- Download a project report as JSON.

The risk indicator is a rule-based heuristic for demonstration. It is not a trained failure prediction model and its score is not the probability that a startup will fail. Keyless market, SWOT, and recommendation drafts contain no verified market facts or external research. AI generated findings can be incorrect; review source links and assumptions.

## Backend API

- `POST /projects` and `GET /projects`
- `POST /projects/{project_id}/market-analysis` and `GET /projects/{project_id}/market-analysis`
- `GET /projects/{project_id}/risk-assessment`
- `POST` and `GET /projects/{project_id}/swot`
- `POST` and `GET /projects/{project_id}/recommendations`
- `GET /projects/{project_id}/report`
