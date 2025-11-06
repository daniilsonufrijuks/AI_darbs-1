# AI_darbs-1

## Environment variables

This project requires two environment variables:

- `HF_TOKEN` — Hugging Face API token
- `OPENAI_API_KEY` — OpenAI API key

You have three common options to provide these values locally:

1) Use a local `.env` file (recommended for local development)

Create a file named `.env` in the project root with the following contents (a template is already included):

```text
HF_TOKEN=your_hugging_face_token_here
OPENAI_API_KEY=your_openai_api_key_here
```

The script will automatically try to load `.env` if `python-dotenv` is installed. To install it:

```powershell
pip install -r requirements.txt
```

2) Set variables for the current PowerShell session (temporary)

```powershell
$env:HF_TOKEN = 'your_hugging_face_token_here'
$env:OPENAI_API_KEY = 'your_openai_api_key_here'
```

3) Persist variables for your Windows user account (will be available in new shells)

```powershell
setx HF_TOKEN "your_hugging_face_token_here"
setx OPENAI_API_KEY "your_openai_api_key_here"
```

Notes:
- `setx` writes to the user environment and requires opening a new shell to take effect.
- Do NOT commit real tokens to version control. Use the provided `.env` template and add `.env` to `.gitignore`.

Quick verification (PowerShell):

```powershell
python -c "import os; print('HF_TOKEN=', bool(os.getenv('HF_TOKEN'))); print('OPENAI_API_KEY=', bool(os.getenv('OPENAI_API_KEY')))"
```

If both print `True`, the variables are available to Python.