# Task-Oriented Semantic Transmission in Smart Ambulance
STEP 1: Install required packages (FIRST CELL)
!pip install -q streamlit pyngrok
🔹 STEP 2: Set ngrok Auth Token (SECOND CELL – SAFE WAY)

⚠️ DO NOT hardcode token in GitHub

# Replace with your token ONLY in Colab
export NGROK_AUTH_TOKEN="PASTE_YOUR_NGROK_TOKEN_HERE"
🔹 STEP 3: Make sure you are in project folder (THIRD CELL)
import os

os.chdir("/content/clinical_dashboard_app")
print("Working directory:", os.getcwd())
🔹 STEP 4: Run Streamlit + ngrok automatically (FINAL CELL)

👉 THIS IS THE MOST IMPORTANT CELL
When you click Run all, this cell will execute last and print the link.

# =====================================================
# FINAL CELL: AUTO-LAUNCH STREAMLIT WITH NGROK
# =====================================================
from pyngrok import ngrok
import time
import os

# Kill any existing tunnels
ngrok.kill()

# Authenticate ngrok using environment variable
ngrok.set_auth_token(os.environ["NGROK_AUTH_TOKEN"])

# Start Streamlit in background
!nohup streamlit run app.py &

print("Starting Streamlit server... please wait")
time.sleep(5)

# Create public tunnel
public_url = ngrok.connect(8501, pooling_enabled=True)

print("=====================================================")
print("✅ DASHBOARD IS LIVE")
print("👉 OPEN THIS LINK IN BROWSER:")
print(public_url)
print("❌ DO NOT USE localhost")
print("=====================================================")
✅ WHAT WILL HAPPEN WHEN YOU CLICK RUN ALL

Streamlit installs

Ngrok token loads

App starts

Ngrok tunnel opens

PUBLIC LINK PRINTS AUTOMATICALLY

Example output:

✅ DASHBOARD IS LIVE
👉 OPEN THIS LINK IN BROWSER:
https://xxxx.ngrok-free.dev
🎓 HOW TO EXPLAIN IN REVIEW / DEMO

You can say:

“When we run all cells in Colab, the Streamlit dashboard starts in the background and ngrok automatically generates a public URL, allowing real-time access to the system without local deployment.”

🔐 IMPORTANT FOR GITHUB (DO THIS)

Add this to .gitignore:

.env
nohup.out

❌ Do NOT push token
❌ Do NOT push nohup.out

✅ OPTIONAL (FOR REPORT)

Add this line:

“The dashboard is deployed temporarily using ngrok to enable public access during demonstrations.”
