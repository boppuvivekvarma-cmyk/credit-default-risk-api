# Web application review guide: Credit Risk Review

Use this alongside [ML_REVIEW.md](ML_REVIEW.md). The end user is a **bank employee reviewing anonymized teaching records**. The public site is a classroom demonstration, not a real bank system.

## One-minute explanation

The employee interface is written in **plain HTML, CSS, and JavaScript**. FastAPI is the Python backend. JavaScript reads the employee's form or CSV choice and sends an HTTP request to FastAPI using `fetch()`. FastAPI validates data, runs the saved ML pipeline, returns a JSON result, and saves the latest analysis in MySQL. JavaScript then shows the probability, review priority, history, and dashboard. The browser **never loads the `.joblib` model or connects to MySQL directly**.

## Architecture: who does which job?

```mermaid
flowchart LR
    A[Bank employee] --> B[HTML form / CSV upload]
    B --> C[Plain JavaScript: fetch request]
    C --> D[FastAPI: validate and score]
    D --> E[Saved Random Forest pipeline]
    D --> F[(MySQL: inputs and latest results)]
    D --> G[JSON response]
    G --> H[JavaScript updates page]
    F --> I[GET /api/overview]
    I --> H
```

| Part | Its job | Main file |
| --- | --- | --- |
| HTML | Defines pages, forms, tables, buttons, and placeholders | `static/index.html` |
| CSS | Light theme, spacing, colours, layout, responsive view | `static/style.css` |
| JavaScript | Reads user actions, calls APIs, draws results and charts | `static/app.js` |
| FastAPI | HTTP endpoints, validation, model calls, JSON responses | `main.py` |
| ML modules | Feature creation, costs, explanation | `src/features.py`, `src/cost.py`, `src/reasons.py` |
| Saved pipeline | Trained model and cutoff; loaded once at server start | `models/credit_risk.joblib` |
| MySQL module | Saves and retrieves analyzed inputs, scores, optional history | `src/storage.py` |
| Deployment | Builds and runs FastAPI on Render | `Dockerfile`, `render.yaml` |

## The exact path from model result to dashboard

1. The employee enters 19 values or uploads a CSV in the browser.
2. `static/app.js` calls `fetch()` inside `analyze()`, `analyzeSingleFile()`, or `runBatch()`.
3. FastAPI receives the request in `main.py` at `/api/predict`, `/api/single`, or `/api/batch`.
4. `account_frame()` or `csv_frame()` validates the inputs. Money entered in INR is converted to the historical model scale.
5. `score_one()` or `score_batch()` calls the **saved** pipeline's `predict_proba()`; no training happens here.
6. `save_scores()` prepares one latest result per account. `storage.upsert_accounts()` writes the 19 inputs to `account_inputs` and the result to `scored_accounts` in MySQL.
7. FastAPI returns JSON containing the real probability, priority, and other result fields. JavaScript displays it immediately.
8. When **Overview** opens, `loadOverview()` calls `GET /api/overview`. FastAPI uses `storage.load_accounts()`, calculates KPI counts, and returns JSON. JavaScript fills the cards, charts, and recent table.

**Important:** The dashboard is not reading the model file itself. It reads **saved results** through the API. Re-analyzing the same ID updates that account's latest dashboard result rather than counting it twice. The uploaded CSV file itself is not stored.

## Common review questions and short answers

**1. Is this Next.js, React, or TypeScript?**  
No. The frontend uses browser-native **HTML, CSS, and plain JavaScript**. Python/FastAPI serves the files and handles the backend.

**2. What is FastAPI?**  
A Python web framework used here to define URL endpoints. It receives requests, validates input, calls the model, and sends JSON responses. `/docs` is its generated API documentation.

**3. What does JavaScript do?**  
It responds to clicks and form submissions, calls FastAPI with `fetch()`, shows errors, and updates page elements. It does **not** train or run the ML model.

**4. How does the browser get a prediction?**  
It sends a `POST` request with customer fields or a CSV. FastAPI validates and scores the input, then returns a JSON probability and review priority. JavaScript renders that response.

**5. What does `POST` mean, and why use it for prediction?**  
`POST` sends a request body, such as JSON form values or a CSV file. The prediction endpoints need these inputs. `GET` is used to read pages, configuration, overview totals, and history.

**6. Does the server retrain when someone visits?**  
No. `main.py` loads `models/credit_risk.joblib` once as the server starts. `src/train.py` runs only when we intentionally retrain.

**7. What happens when someone uploads a CSV?**  
`/api/batch` checks the file and required columns, scores each valid row, saves latest analyzed inputs/results, and returns scored rows. JavaScript shows the queue and offers a scored CSV download. The original uploaded file is not saved.

**8. How does Customer ID search work?**  
The employee selects a CSV and enters the **exact** ID. `/api/lookup` checks that CSV and returns matching rows, preserving leading zeros. If IDs repeat, the employee chooses the correct row. The ID never enters the model.

**9. Why is there no database connection in JavaScript?**  
Database credentials must stay on the server. JavaScript calls FastAPI; `src/storage.py` talks to MySQL using private server settings.

**10. What is stored in MySQL?**  
`account_inputs` holds the 19 validated inputs and source; `scored_accounts` holds the latest probability and priority; `prediction_history` holds results only when explicitly saved. A private hash joins account inputs to results without storing raw customer IDs.

**11. How does the dashboard update?**  
Successful scoring writes to MySQL. Opening Overview calls `/api/overview`, which reads those scores and computes the six cards and recent results. The page is dynamic; counts are not hardcoded.

**12. What do the six KPI cards mean?**  
Total analyzed accounts; high, medium, and low risk-band counts; predicted defaults flagged at the saved cutoff; and portfolio exposure. Exposure is shown as **N/A** because verified outstanding balances are missing.

**13. What is the difference between probability and priority?**  
Probability is the model's next-month default estimate. Priority converts it into routine, manual, or priority **review queues**. Neither is an approval or rejection.

**14. What does the Review policy page do?**  
It sends hypothetical false-alarm and missed-default costs to `/api/policy`. The backend recalculates costs on **saved validation predictions** and returns a cost curve and optimal cutoff. It does not retrain or overwrite the saved model.

**15. What does the guidance assistant do?**  
`answers` in `static/app.js` contains reviewed educational responses. It is a guided FAQ, **not** an external AI chatbot or a source of new predictions.

**16. How are bad inputs handled?**  
Browser forms require fields, and FastAPI performs the final validation. Missing fields, invalid repayment codes, bad CSVs, and oversized uploads produce error responses shown in the page.

**17. Can this be used with real bank records?**  
No. The public demo has no employee login or authorized bank data feed. Only anonymized teaching files should be used. A real deployment would require controlled access, approved data, governance, and independent model validation.

**18. Why Docker on Render?**  
The `Dockerfile` installs pinned Python packages, copies the app and model, and starts Uvicorn. Render hosts that container and exposes its HTTPS URL. Docker is deployment packaging; the frontend remains plain HTML/CSS/JS.

## Find the relevant function quickly

In VS Code, press **Ctrl+Shift+F**, type the name below, and open the matching file. Or use **Ctrl+P** to jump to a filename.

| What you are showing | Browser JavaScript | FastAPI / Python |
| --- | --- | --- |
| Starting the app and reading settings | `start()` | `config()` in `main.py` |
| Moving between pages | `show()` | `index()` serves HTML |
| Dashboard cards and charts | `loadOverview()`, `bar()` | `overview()` → `storage.load_accounts()` → `dashboard_counts()` |
| Manual account scoring | form handler in `bind()`, `analyze()` | `predict()` → `account_frame()` → `score_one()` |
| One-row CSV | `analyzeSingleFile()` | `single_csv()` → `csv_frame()` → `score_one()` |
| Exact Customer ID lookup | `lookupAccount()` | `lookup()` → `lookup_account()` in `src/data_prep.py` |
| Batch CSV and review queue | `runBatch()`, `renderQueue()` | `batch()` → `score_batch()` in `src/cost.py` |
| Save and view history | `analyze()`, `loadHistory()`, `renderHistory()` | `add_history()`, `history()` → `src/storage.py` |
| Cost simulation | `loadPolicy()`, `drawCurve()` | `policy()` → `threshold_table()` in `src/cost.py` |
| FAQ assistant | `answers`, handler in `bind()` | No model/API call for FAQ answers |

## JavaScript concepts used, in plain words

| Concept | How this project uses it |
| --- | --- |
| **DOM selection** | `$()` finds an element such as the KPI container by ID. |
| **Events** | `onclick`, `onsubmit`, and `oninput` respond to employee actions. |
| **`fetch()`** | Sends HTTP requests from the browser to FastAPI. |
| **`async` / `await`** | Waits for server results without freezing the page. |
| **JSON** | Carries structured prediction and dashboard data between backend and browser. |
| **`FormData`** | Sends CSV files as multipart uploads. |
| **Arrays and `map()` / `filter()`** | Builds rows and filters the scored queue. |
| **Template literals** | Builds small HTML fragments from returned data. |
| **State object** | Keeps the current scored batch and settings in browser memory. |
| **`try` / `catch`** | Turns API or parsing failures into visible messages. |
| **HTML escaping** | `escapeHtml()` protects text inserted into generated HTML. |

## Three-minute presentation demo

1. Open **Overview** and explain that cards come from scored records in MySQL.
2. Open **Review a file**, download a practice CSV, upload it, and show the queue and scored CSV download.
3. Open **Review one account**, search an exact ID from that CSV, analyze it, and show the probability and six-month history.
4. Open **Review policy** and change the assumed costs to show the threshold-versus-cost tradeoff.
5. Open `/docs` briefly to show the FastAPI endpoints. Keep the ML comparison in the separate faculty report, not on the employee screen.

**Local start command:** `python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000`. The live classroom demo is at `https://credit-default-risk-api-vivek.onrender.com/`.
