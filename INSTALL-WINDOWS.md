# Installing on Windows (from a ZIP download)

This guide takes you from a downloaded ZIP file to the app running in your browser on Windows 10 or 11. It takes about 20 to 30 minutes the first time.

> This is a research platform, not a diagnostic device. Do not use it for clinical decisions.

## What you will end up with

| Part | Address | Purpose |
|---|---|---|
| Frontend (React) | http://127.0.0.1:5173 | The website you use |
| Backend (FastAPI) | http://127.0.0.1:8000/docs | The API behind the website |
| Database (MySQL 8) | localhost:3306 | Stores users, patients and reports |

---

## Step 1: Install the required software (one time only)

Install these three programs. If you already have them, skip to Step 2.

### 1.1 Python 3.11 or 3.12

1. Download from https://www.python.org/downloads/windows/ (choose 3.11.x or 3.12.x, "Windows installer (64-bit)").
2. Run the installer.
3. **Important:** on the first screen, tick **"Add python.exe to PATH"**, then click **Install Now**.

### 1.2 Node.js (LTS)

1. Download the **LTS** version from https://nodejs.org/.
2. Run the installer and accept the defaults.

### 1.3 MySQL 8

1. Download **MySQL Installer for Windows** from https://dev.mysql.com/downloads/installer/ (the larger "mysql-installer-community" file). You can click "No thanks, just start my download".
2. Run it and choose **Server only** (or **Custom** and pick MySQL Server 8.x).
3. Keep clicking **Next / Execute** until you reach **Accounts and Roles**.
4. Set a **root password** and **write it down**. You will need it later.
5. On **Windows Service**, keep **"Configure MySQL Server as a Windows Service"** and **"Start the MySQL Server at System Startup"** ticked.
6. Finish the installer.

> Avoid installing MySQL with `winget`. It often fails with "Another installation is already in progress" (exit code 1618) and leaves the server unconfigured (`mysqld: Failed to open required defaults file`). The MySQL Installer above runs the configuration step for you.

### 1.4 Check everything is installed

Close any open terminals, then open a **new PowerShell** window (Start menu, type "PowerShell") and run:

```powershell
python --version
node --version
npm --version
```

Each command should print a version number. If one says "not recognized", restart your computer and try again. If it still fails, reinstall that program.

---

## Step 2: Extract the ZIP

> **From GitHub (Code > Download ZIP):** the AI models are a second download. Get `models-and-reference.zip` from the *Releases* page, leave it in Downloads, and after opening PowerShell in the project folder (below) run
> `Expand-Archive "$HOME\Downloads\models-and-reference.zip" . -Force`. Then `backend\model` contains five `.pt` files.

1. Right-click the downloaded ZIP and choose **Extract All...**. Do not run the app from inside the ZIP.
2. Extract it to a simple location, for example `C:\Projects\`.
3. Open the extracted folder. Sometimes the ZIP contains a folder inside another folder. Keep opening folders until you see `backend`, `frontend`, `database` and `README.md` together. **This is the project folder.**
4. **If the project folder contains a `.venv` folder, or `frontend` contains a `node_modules` folder, delete them.** They were created on another computer and will not work on yours. You will create fresh ones below.

### Open PowerShell in the project folder

In File Explorer, open the project folder, click the address bar, type `powershell` and press **Enter**. A PowerShell window opens already inside the project folder.

All commands below are run from this project folder unless a step says otherwise.

---

## Step 3: Set up the database

Run this once to create the `breast_cancer` database and its tables:

```powershell
cmd /c "mysql -u root -p < database\schema.sql"
```

Type your MySQL root password when asked. No output means success.

If you already have a `breast_cancer` database from an older version of this project, also run this once (it keeps your records; skip a line that you already ran):

```powershell
cmd /c "mysql -u root -p breast_cancer < database\upgrade_phase2_schema.sql"   # only if it was made before version 2
cmd /c "mysql -u root -p breast_cancer < database\upgrade_phase3_schema.sql"   # only if it was made before version 3
```

**If you see `'mysql' is not recognized`**, add MySQL to the PATH for this window, then run the command again (change `8.4` to your installed version if different):

```powershell
$env:Path += ";C:\Program Files\MySQL\MySQL Server 8.4\bin"
cmd /c "mysql -u root -p < database\schema.sql"
```

> Why `cmd /c`? PowerShell does not support the `<` redirect, so `mysql -u root -p < database\schema.sql` fails when typed directly into PowerShell.

---

## Step 4: Set up the backend

### 4.1 Allow PowerShell to run the virtual environment script (one time)

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Answer `Y` if asked.

### 4.2 Create the Python environment and install packages

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

After activation, your prompt starts with `(.venv)`. The install takes a few minutes.

### 4.3 Create the backend settings file

```powershell
Copy-Item backend\.env.example backend\.env
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The second command prints a long random string. Copy it.

Open the settings file:

```powershell
notepad backend\.env
```

Change these lines and save the file:

```ini
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_root_password
SECRET_KEY=paste_the_long_random_string_here
```

Leave the other lines as they are.

---

## Step 5: Set up the frontend

```powershell
cd frontend
Copy-Item .env.example .env
npm install
cd ..
```

`npm install` takes a few minutes. Warnings about `npm audit` are normal and can be ignored. Do **not** run `npm audit fix --force`.

---

## Step 6: Start the app

The app needs **two PowerShell windows open at the same time**. Open both in the project folder (see Step 2).

### Window 1: backend

```powershell
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --reload
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. Keep this window open.

### Window 2: frontend

```powershell
cd frontend
npm run dev
```

Wait for `Local: http://127.0.0.1:5173/`. Keep this window open.

### Open the app

1. Go to http://127.0.0.1:5173 in your browser.
2. Click **Create an account** and register.

   ![Create account page](docs/screenshots/v3/02-register.png)

3. You are now signed in to the research dashboard.

   ![Research dashboard](docs/screenshots/v3/09-dashboard.png)

To stop the app, press **Ctrl + C** in each PowerShell window.

---

## Step 7: Check that everything works

Open http://127.0.0.1:8000/api/health. You should see:

```json
{"status":"ok","database":"ok","model":"ready"}
```

- `"database":"ok"` means the backend is connected to MySQL.
- `"model":"ready"` means the five AI models and the reference images were found and checked. If it says `not_verified`, a file in `backend\model` or `backend\reference` is missing or changed; extract the ZIP again (from GitHub: repeat the `Expand-Archive` command of Step 2).

![Health check result](docs/screenshots/v3/16-api-health.png)

The full API documentation is at http://127.0.0.1:8000/docs:

![API documentation](docs/screenshots/v3/17-api-docs.png)

---

## Starting the app again later

You only do Steps 1 to 5 once. Next time, open two PowerShell windows in the project folder and run:

```powershell
# Window 1
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --reload
```

```powershell
# Window 2
cd frontend
npm run dev
```

Then open http://127.0.0.1:5173.

---

## Optional: language model for the question box

The question box on the result page works without this: it then shows the matching project notes. For written answers, install a small language model that runs only on your PC (about 1.8 GB to download, 8 GB of memory recommended). It was fine-tuned in this project:

1. Install Ollama from https://ollama.com/download.
2. Download `breast-ai-assistant.gguf` from the GitHub *Releases* page (version 3.1.0) into your Downloads folder.
3. Run this in a new PowerShell window in the project folder, then ask a question on a result page:

```powershell
Move-Item "$HOME\Downloads\breast-ai-assistant.gguf" ml\llm\
cd ml\llm
ollama create breast-ai-assistant -f Modelfile
```

Without this file you can use a general model instead: `ollama pull gemma3:4b`. The website finds it by itself. In our tests it made more mistakes.

It can make mistakes. Ask in English for the best answers.

---

## Optional: make your account an administrator

Register the account first, then run (replace the email with yours):

```powershell
mysql -u root -p -e "UPDATE breast_cancer.users SET role = 'admin' WHERE email = 'you@example.org';"
```

Sign out and sign in again. You will see the admin pages (users and audit logs) in the sidebar.

![User management page](docs/screenshots/v3/14-admin-users.png)

---

## Tour of the app

What each page looks like after a successful install. The screenshots use a demo admin account with made-up patients.

### Public pages

| Page | Screenshot |
|---|---|
| Home (`/about`) | ![Home](docs/screenshots/v3/01-landing.png) |
| Create account (`/register`) | ![Create account](docs/screenshots/v3/02-register.png) |
| Sign in (`/login`) | ![Sign in](docs/screenshots/v3/03-login.png) |

### Research workspace

| Page | Screenshot |
|---|---|
| Overview dashboard | ![Dashboard](docs/screenshots/v3/09-dashboard.png) |
| Patients list | ![Patients](docs/screenshots/v3/04-patients.png) |
| Add patient | ![Add patient](docs/screenshots/v3/05-patient-new.png) |
| Patient profile | ![Patient profile](docs/screenshots/v3/08-patient-profile.png) |
| New analysis | ![New analysis](docs/screenshots/v3/06-analysis-upload.png) |
| Several images at once | ![Several images](docs/screenshots/v3/21-several-images.png) |
| Analysis result | ![Analysis result](docs/screenshots/v3/07-result-benign.png) |
| Compare two scans | ![Compare](docs/screenshots/v3/23-compare.png) |
| Question box | ![Question box](docs/screenshots/v3/24-question-box.png) |
| Reference images | ![Reference images](docs/screenshots/v3/20-reference-library.png) |
| Prediction history | ![Prediction history](docs/screenshots/v3/10-history.png) |
| Reports | ![Reports](docs/screenshots/v3/11-reports.png) |
| Model information | ![Model information](docs/screenshots/v3/12-model-card.png) |
| Profile and settings | ![Profile](docs/screenshots/v3/13-profile.png) |


### Administration (admin accounts only)

| Page | Screenshot |
|---|---|
| User management | ![User management](docs/screenshots/v3/14-admin-users.png) |
| Audit logs | ![Audit logs](docs/screenshots/v3/15-admin-audit.png) |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python`, `node` or `npm` is not recognized | Close and reopen PowerShell. If it still fails, restart Windows. For Python, reinstall with "Add python.exe to PATH" ticked. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run Step 4.1 again. |
| `uvicorn` is not recognized | The virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1` from the project folder first. |
| `mysql` is not recognized | Add MySQL to the PATH as shown in Step 3. |
| `Access denied for user 'root'@'localhost'` | Wrong password in `backend\.env` or at the prompt. Check `MYSQL_PASSWORD`. |
| Health page shows `"database"` with an error | MySQL is not running. Open **Services** (Start menu, type "services"), find **MySQL80** (or similar) and click **Start**. |
| `Unknown database 'breast_cancer'` | Step 3 was not run, or failed. Run it again. |
| The website loads but sign in or register fails | The backend window is not running, or it shows an error. Check Window 1. |
| You are signed out after refreshing the page | Expected. For security, the sign-in token is kept in memory only. Sign in again. |
| `Address already in use` / port 8000 or 5173 busy | Another copy is already running. Close the other PowerShell window, or restart your computer. |
| Strange errors from `.venv` or `node_modules` | They were probably copied from another computer. Delete `.venv` and `frontend\node_modules`, then repeat Steps 4.2 and 5. |
