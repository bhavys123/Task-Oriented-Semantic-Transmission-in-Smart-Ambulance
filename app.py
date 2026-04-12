import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import os
import random
import pyrebase
import firebase_admin
from firebase_admin import credentials
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Temporarily disable encryption for debugging purposes.
# When ready to re-enable, uncomment 'from cryptography.fernet import Fernet'
# and revert the get_fernet_cipher, encrypt_data, and decrypt_data functions
# to their original (encrypting/decrypting) implementations.
# from cryptography.fernet import Fernet
import base64
import datetime # Import datetime for timestamp handling
import json # Import json for secrets handling


# Import the new ambulance UI module
import ambulance_ui


# --- Page Configuration ---
st.set_page_config(page_title="Smart Ambulance Clinical Dashboard", page_icon="🚑", layout="wide")

# New function to get theme base
def get_streamlit_theme_base():
    """Retrieves the current Streamlit theme base (light or dark)."""
    return st.config.get_option('theme.base')

# --- [UI ENHANCEMENT] Custom CSS for a professional look (Theme-aware, Improved Dashboard Cards) ---
def load_css():
    """Injects custom CSS for styling the application, adapting to Streamlit's theme."""
    theme_base = get_streamlit_theme_base()

    if theme_base == 'light':
        background_color_app = '#FFFFFF'
        background_color_sidebar = '#F0F2F6'
        text_color_general = '#31333F'
        card_background = '#F8F9FA'
        card_border = '#E0E0E0'
        shadow_color = 'rgba(0,0,0,0.1)'
        header_color_critical = '#DC3545'
        header_color_warning = '#FFC107'
        header_color_normal = '#28A745'
        header_color_error = '#6C757D'
        metric_label_color = '#6C757D'
        suggested_action_bg = '#E9ECEF'
        suggested_action_text = '#007BFF'
        custom_divider_color = '#E0E0E0'
        alert_text_color = '#31333F' # For alert list items
        detail_label_color = '#6C757D' # For detail labels like "Consciousness"

    else: # Dark mode (default and explicitly set)
        background_color_app = '#0E1117'
        background_color_sidebar = '#161A25'
        text_color_general = '#FAFAFA'
        card_background = '#1E222B'
        card_border = '#303642'
        shadow_color = 'rgba(0,0,0,0.3)'
        header_color_critical = '#D9534F'
        header_color_warning = '#F0AD4E'
        header_color_normal = '#5CB85C'
        header_color_error = '#4A5469'
        metric_label_color = '#A0A0A0'
        suggested_action_bg = '#283040'
        suggested_action_text = '#87CEEB'
        custom_divider_color = '#303642'
        alert_text_color = '#FAFAFA'
        detail_label_color = '#A0A0A0'


    css = f"""
    <style>
        /* --- General Theme --- */
        body {{
            color: {text_color_general};
        }}
        .stApp {{
            background-color: {background_color_app};
        }}
        h1, h2, h3, h4, h5, h6 {{
            color: {text_color_general};
        }}
        /* Target sidebar for background color */
        .st-emotion-cache-18ni7ap {{ /* This class targets the sidebar in recent Streamlit versions */
            background-color: {background_color_sidebar};
        }}

        /* --- Login/Reset Page: Simplified UI (using Streamlit defaults with subtle form background) --- */
        .stForm {{
            background-color: {card_background};
            padding: 30px;
            border-radius: 10px;
            border: 1px solid {card_border};
            box-shadow: 0 4px 8px 0 {shadow_color};
            margin-bottom: 20px;
        }}
        .stForm h3 {{
            margin-top: 0;
            margin-bottom: 25px;
            font-size: 1.8rem;
            color: {text_color_general};
            text-align: center;
        }}


        /* --- Patient Cards --- */
        .patient-card {{
            background-color: {card_background};
            border-radius: 10px;
            padding: 0;
            margin-bottom: 20px; /* Increased spacing between rows of cards */
            border: 1px solid {card_border};
            box-shadow: 0 4px 8px 0 {shadow_color};
            transition: 0.3s;
            display: flex;
            flex-direction: column;
            height: 100%; /* Important for equal height in a row */
        }}
        .patient-card:hover {{
            box-shadow: 0 8px 16px 0 {shadow_color.replace('0.2', '0.4')}; /* Adjust shadow on hover */
            border: 1px solid #4A5469; /* Keep a distinct hover border */
        }}
        .card-header {{
            padding: 12px 20px; /* Consistent padding for header content */
            border-radius: 8px 8px 0 0;
            margin-bottom: 0; /* Remove margin-bottom from header as card-body provides top padding */
            color: white;
            font-weight: bold;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 1.1rem;
        }}
        .card-body {{ /* New class for the main content block to allow flex-grow */
            flex-grow: 1; /* Allows this area to expand and push the button down */
            padding: 20px; /* Consistent padding for the body content */
            display: flex; /* Make body a flex container too for internal spacing */
            flex-direction: column;
        }}

        .card-header-critical {{ background-color: {header_color_critical}; }}
        .card-header-warning {{ background-color: {header_color_warning}; }}
        .card-header-normal {{ background-color: {header_color_normal}; }}
        .card-header-error {{ background-color: {header_color_error}; }}

        /* --- Metrics Display --- */
        .metric-container {{
            text-align: center;
            padding: 5px 0;
            margin-bottom: 5px; /* Spacing below each metric */
        }}
        .metric-label {{
            font-size: 0.85rem;
            color: {metric_label_color};
            margin-bottom: 3px;
        }}
        .metric-value {{
            font-size: 1.7rem;
            font-weight: bold;
            color: {text_color_general};
            line-height: 1.2;
        }}
        .metric-delta {{
            font-size: 0.9rem; /* Increased delta font size */
            font-weight: bold;
            margin-top: 3px;
        }}
        .delta-up {{ color: #5CB85C; }} /* Keep these constant for consistency */
        .delta-down {{ color: #D9534F; }} /* Keep these constant for consistency */

        /* --- Custom Dividers & Details --- */
        .custom-divider {{
            margin-top: 15px;
            margin-bottom: 15px;
            border-top: 1px solid {custom_divider_color};
        }}
        .detail-label {{
            font-weight: bold;
            color: {detail_label_color};
            margin-bottom: 5px;
            display: block; /* Make label block for better spacing */
        }}
        .detail-value-conscious {{ color: #5CB85C; font-weight: bold; }}
        .detail-value-unconscious {{ color: #D9534F; font-weight: bold; }}
        .detail-value-drowsy/confused {{ color: #F0AD4E; font-weight: bold; }}


        /* Style for Suggested Action */
        .suggested-action {{
            display: inline-block;
            background-color: {suggested_action_bg};
            color: {suggested_action_text};
            padding: 5px 10px;
            border-radius: 5px;
            font-weight: bold;
            margin-top: 5px;
            font-size: 0.95rem;
        }}


        /* --- Alert List Styling --- */
        .alert-list {{
            margin-bottom: 15px; /* Space below alerts list */
        }}
        .alert-list ul {{
            padding-left: 20px;
            margin: 5px 0 0 0;
            list-style-type: disc;
            color: {alert_text_color};
        }}
        .alert-list li {{
            margin-bottom: 3px;
            font-size: 0.9rem;
        }}

        /* Specific styling for Possible Cause label */
        .card-body .detail-label:nth-of-type(1) {{ /* Targeting the first detail-label in card-body, often "Consciousness" */
            margin-top: 10px; /* Add some space above consciousness */
        }}


        /* --- Buttons --- */
        .stButton>button {{
            border-radius: 8px;
            border: 1px solid #007BFF;
            background-color: transparent;
            color: #007BFF;
            width: 100%;
            transition: 0.3s;
            padding: 8px 12px;
            font-size: 1rem;
            margin-top: 10px; /* Space above buttons */
        }}
        .stButton>button:hover {{
            background-color: #007BFF;
            color: white;
            border: 1px solid #007BFF;
        }}
        .stButton>button:focus {{
            box-shadow: none !important;
        }}

        /* Style for the 'View Full Details' button */
        /* This rule helps push the button to the bottom of the flex column */
        .patient-card .stButton:last-child {{
            margin-top: auto;
            padding: 20px;
            padding-top: 0;
        }}
        .patient-card .stButton:last-child button {{
             margin-top: 0;
        }}

        /* General Streamlit component styling */
        .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {{
            font-size:1.2rem;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}
        .stNotification {{
            padding: 10px;
            border-radius: 8px;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# --- Firebase Authentication ---
@st.cache_resource
def initialize_firebase():
    """Initializes Firebase Admin SDK and Pyrebase."""
    try:
        if "firebase_credentials" not in st.secrets or "firebase_config" not in st.secrets:
             st.error("🚨 Firebase configuration is missing from Streamlit secrets.")
             st.warning("Please ensure you have a `.streamlit/secrets.toml` file with your credentials.")
             secrets_file_path = os.path.join(".streamlit", "secrets.toml")
             if os.path.exists(secrets_file_path):
                 st.error(f"DEBUG: Raw content of secrets.toml being read by Streamlit:")
                 with open(secrets_file_path, "r", encoding='utf-8') as f:
                     st.code(f.read(), language='toml')
             return None

        firebase_creds = dict(st.secrets["firebase_credentials"])
        firebase_config = dict(st.secrets["firebase_config"])

        if not firebase_admin._apps:
            if "type" not in firebase_creds or "private_key" not in firebase_creds:
                 st.error("Firebase credentials in secrets.toml are malformed. Check 'type' and 'private_key'.")
                 return None
            cred = credentials.Certificate(firebase_creds)
            firebase_admin.initialize_app(cred)

        # Pyrebase initialization
        full_pyrebase_app = pyrebase.initialize_app(firebase_config)
        return full_pyrebase_app.auth()
    except Exception as e:
        st.error(f"🚨 Firebase initialization failed: {e}")
        st.info(f"DEBUG (initialize_firebase): st.secrets content at failure: {st.secrets.to_dict()}")
        return None

def reset_password_page():
    """Renders the password reset page and handles the reset request."""
    st.title("Reset Password")

    _, col, _ = st.columns([1, 1.2, 1])

    with col:
        with st.form("reset_password_form", clear_on_submit=False):
            st.markdown("<h3>Reset Password</h3>", unsafe_allow_html=True)
            email_for_reset = st.text_input("Enter your registered email", placeholder="user@ambulance.in", key="reset_email_input")
            submit_reset_button = st.form_submit_button("Send Reset Link", use_container_width=True, key="send_reset_link_button")

            if submit_reset_button:
                if not email_for_reset:
                    st.error("Please enter your email address.")
                else:
                    auth = initialize_firebase()
                    if auth:
                        try:
                            with st.spinner("Sending password reset link..."):
                                auth.send_password_reset_email(email_for_reset)
                                st.success("A password reset link has been sent to your email address. Please check your inbox (including spam/junk folder).")
                        except Exception as e:
                            error_message_display = "An authentication error occurred."
                            try:
                                error_info = e.args[1]
                                if isinstance(error_info, dict) and 'code' in error_info:
                                    error_code = error_info['code']
                                    firebase_message = error_info.get('message', 'No specific message from Firebase.')
                                    if error_code == 'AUTH_EMAIL_NOT_FOUND':
                                        error_message_display = "No user found with that email address. Please check the email and try again."
                                    else:
                                        error_message_display = f"Firebase error: {error_code} - {firebase_message}"
                                else:
                                    error_message_display = f"Failed to send reset link: {e}. Please try again later."
                            except (IndexError, KeyError, TypeError):
                                error_message_display = f"An unexpected error occurred during reset: {e}"
                            st.error(error_message_display)

        if st.button("Back to Login", use_container_width=True, key="back_to_login_reset_button"):
            st.session_state.show_reset_password_form = False
            if 'user_type_for_reset' in st.session_state:
                st.session_state.user_type = st.session_state.user_type_for_reset
                del st.session_state['user_type_for_reset']
            else:
                if 'user_type' in st.session_state:
                    del st.session_state['user_type']
            st.rerun()

def doctor_login_page():
    """Renders the login page for doctors and handles authentication."""
    st.title("Login to Smart Ambulance Dashboard")

    _, col, _ = st.columns([1, 1.2, 1])

    with col:
        with st.form("doctor_login_form", clear_on_submit=False): # Unique key for doctor login form
            st.markdown("<h3>Doctor Login</h3>", unsafe_allow_html=True)
            email = st.text_input("Email", placeholder="user@ambulance.in", key="doctor_login_email_input")
            password = st.text_input("Password", type="password", placeholder="••••••••", key="doctor_login_password_input")
            submit_button = st.form_submit_button("Login", use_container_width=True, key="doctor_login_submit_button")

            if submit_button:
                if not email or not password:
                    st.error("Email and Password are required.")
                else:
                    auth = initialize_firebase()
                    if auth:
                        try:
                            with st.spinner("Authenticating..."):
                                user = auth.sign_in_with_email_and_password(email, password)
                                st.session_state.logged_in = True
                                st.session_state.user_email = user['email']
                                st.session_state.user_type = "doctor"
                                st.rerun()
                        except Exception as e:
                            error_message_display = "Authentication failed: An unexpected error occurred."
                            try:
                                error_info = e.args[1]
                                if isinstance(error_info, dict) and 'code' in error_info:
                                    error_code = error_info['code']
                                    firebase_message = error_info.get('message', 'No specific message from Firebase.')
                                    if error_code == 'AUTH_INVALID_EMAIL':
                                        error_message_display = "Invalid email format. Please check your email."
                                    elif error_code == 'AUTH_WRONG_PASSWORD':
                                        error_message_display = "Incorrect password. Please try again."
                                    elif error_code == 'AUTH_USER_NOT_FOUND' or error_code == 'AUTH_INVALID_LOGIN_CREDENTIALS':
                                        error_message_display = "No user found with that email or invalid credentials."
                                    else:
                                        error_message_display = f"Firebase error: {error_code} - {firebase_message}"
                                else:
                                    error_message_display = f"Authentication failed: {e}"
                            except (IndexError, KeyError, TypeError):
                                error_message_display = f"An unexpected authentication error occurred: {e}"
                            st.error(error_message_display)

        if st.button("Forgot Password?", use_container_width=True, key="doctor_forgot_password_button"):
            st.session_state.show_reset_password_form = True
            st.session_state.user_type_for_reset = "doctor"
            st.rerun()

        if st.button("Back to User Type Selection", use_container_width=True, key="back_to_role_selection_doc"):
            st.session_state.logged_in = False
            if 'user_type' in st.session_state:
                del st.session_state['user_type']
            if 'user_type_for_reset' in st.session_state:
                del st.session_state['user_type_for_reset']
            st.rerun()


# --- [UI DESIGN] Protocol Library (COMPLETE) ---
PROTOCOLS = {
"Primary Survey": """
🟩 **Initial Assessment (Primary Survey – ABCDE)**
- **A (Airway):** Check if blocked. If so, clear manually, suction, or insert an airway adjunct.
- **B (Breathing)::** Check if breathing. If not, give 2 rescue breaths, provide O₂, or use a bag-valve-mask.
- **C (Circulation):** Check for a pulse. If absent, start CPR and attach an AED. If major bleeding, apply direct pressure.
- **D (Disability):** Check consciousness using the AVPU scale. If unresponsive, protect the airway.
- **E (Exposure):** Fully expose the patient to check for injuries, burns, bleeding, or fractures.
""",
"Direct Pressure": """
🟥 **For Major Bleeding**
- **Apply Direct Pressure:** Use sterile gauze to apply firm, direct pressure to the wound.
- **If Bleeding Continues:** For limb injuries, apply a tourniquet proximal to the wound.
- **Internal Bleeding Signs:** If suspected, keep the patient flat and slightly elevate their legs.
- **Monitor Vitals:** Re-check vital signs every 2-3 minutes.

*💡 Note: Administer oxygen and ensure rapid transport to a trauma center.*
""",
"Start CPR": """
🟦 **For Cardiac Arrest (No Breathing / No Pulse)**
- **Start CPR:** Begin high-quality chest compressions immediately.
- **Attach Defibrillator:** As soon as available, attach an AED or manual defibrillator.
- **Follow Prompts:** Follow the voice commands from the AED. Minimize interruptions.
- **Continue Until ROSC:** Continue CPR until there is a return of spontaneous circulation (ROSC) or care is transferred.
""",
"Administer Oxygen": """
🟨 **For Respiratory Distress (SpO₂ < 94%)**
- **Give High-Flow Oxygen:** Administer 10–15 L/min via a non-rebreather mask.
- **Check for Wheezing:** If present, administer a bronchodilator (e.g., salbutamol).
- **Suspect Cardiac Cause:** If cyanosis or chest pain is present, move to the cardiac protocol.
""",
"Administer Medication": """
🟧 **For Suspected Heart Attack / Chest Pain**
- **Administer Oxygen:** Ensure the patient is receiving oxygen.
- **Administer Aspirin:** Give chewable aspirin if the patient is conscious and not allergic.
- **Monitor ECG:** If available, establish ECG monitoring to check for changes.
- **Prepare for Defibrillation:** Have the defibrillator ready and attached.

*💡 Note: Ensure rapid transport to a cardiac center.*
""",
"Recovery Position": """
🟪 **For Unconscious but Breathing Patient**
- **Place in Recovery Position:** Carefully roll the patient onto their left side.
- **Maintain Airway:** Ensure the head is tilted back to keep the airway open.
- **Monitor Continuously:** Monitor breathing and pulse every minute.
""",
"Immobilize Limb": """
🟫 **For Suspected Fracture / Major Trauma**
- **Immobilize Limb:** Secure the injured limb using a splint to prevent further movement.
- **Control Bleeding:** Address any associated bleeding with direct pressure.
- **Avoid Movement:** Do not attempt to straighten a deformed limb. Splint it as it lies.
""",
"Cool Burns": """
⚫ **For Burns**
- **Cool the Burn:** Cool the area with clean water for 10-20 minutes. Do not use ice.
- **Cover the Burn:** Apply a sterile, non-stick dressing. Do not use any ointments.
- **Monitor for Shock:** Be vigilant for signs of shock (low BP, rapid pulse).
""",
"Manage Shock": """
⚪ **For Shock (Low BP, Rapid Pulse, Pale, Sweaty)**
- **Position the Patient:** Lay the patient flat on their back.
- **Elevate Legs:** Raise the patient's legs (unless head/spine trauma is suspected).
- **Administer Oxygen:** Provide high-flow oxygen.
- **Control Bleeding:** Ensure any external bleeding is controlled.
- **Keep Warm:** Use a blanket to keep the patient warm.
""",
"Seizure Care": """
🔵 **For an Active Seizure**
- **Ensure Safety:** Protect the patient from injury. Do not restrain them.
- **Post-Seizure Care:** Once the seizure stops, place the patient in the recovery position.
- **Check ABCs:** Check airway and breathing.
- **Prolonged Seizure:** If seizure > 5 mins, administer emergency medication per protocol.
""",
"Default": """
🔶 **Ongoing Care & Transport**
- Continue any required interventions (oxygen, IV fluids).
"""
}

# --- MASSIVELY EXPANDED CLINICAL KNOWLEDGE BASE (COMPLETE) ---
knowledge_base_source = [
    (["unconscious", "unknown cause"], ["no response", "limp"], "Unconscious - unknown cause", "Check airway, breathing, circulation (ABC), oxygen, rapid transport", "Hypoxia, brain damage", "Recovery Position"),
    (["unconscious", "head injury"], ["vomiting", "unequal pupils"], "Unconscious - head injury", "Airway, cervical spine immobilization, oxygen, transport", "Brain hemorrhage", "Immobilize Limb"), # Immobilize cervical spine (part of trauma)
    (["unconscious", "hypoglycemia"], ["sweating", "confusion"], "Unconscious - hypoglycemia", "IV glucose if available, monitor airway, transport", "Seizure, brain injury", "Recovery Position"),
    (["unconscious", "cardiac arrest"], ["no pulse", "no breathing"], "Unconscious - cardiac arrest", "CPR, defibrillation if available, rapid transport", "Death", "Start CPR"),
    (["chest pain", "mi"], ["crushing chest pain", "sweating"], "Chest Pain - MI", "Oxygen, ECG, aspirin, rapid transport", "Cardiac arrest", "Administer Medication"), # FIXED: Directly maps to Administer Medication
    (["chest pain", "angina"], ["pressure", "mild sob"], "Chest Pain - Angina", "Oxygen, monitor vitals, transport", "Risk of MI", "Administer Medication"),
    (["chest pain", "pulmonary embolism"], ["sudden chest pain", "dyspnea"], "Chest Pain - Pulmonary embolism", "Oxygen, monitor vitals, transport", "Cardiac arrest", "Administer Oxygen"),
    (["chest pain", "pneumothorax"], ["sharp pain", "dyspnea"], "Chest Pain - Pneumothorax", "Oxygen, monitor, rapid transport", "Respiratory failure", "Administer Oxygen"),
    (["accident", "trauma", "fracture"], ["pain", "swelling", "deformity", "bleeding"], "Accident/Trauma - fracture", "Immobilize, control bleeding, monitor vitals, transport", "Blood loss, infection, shock", "Immobilize Limb"),
    (["bleeding", "hemorrhage"], ["major bleeding", "trauma", "laceration"], "Major Bleeding / Hemorrhage", "Apply Direct Pressure, elevate limb, consider tourniquet for uncontrollable limb bleeding", "Hypovolemic Shock", "Direct Pressure"),
    (["accident", "trauma", "head injury"], ["confusion", "vomiting"], "Accident/Trauma - head injury", "Airway, cervical immobilization, oxygen, transport", "Brain bleed, coma", "Immobilize Limb"), # Head injury implies possible spinal, so Immobilize Limb for trauma
    (["accident", "trauma", "spinal injury"], ["paralysis", "numbness"], "Accident/Trauma - spinal injury", "Spinal immobilization, airway, transport", "Permanent Disability", "Immobilize Limb"),
    (["fever", "sepsis"], ["low bp", "confusion", "high temp"], "Fever - sepsis", "Oxygen, IV fluids, rapid transport", "Organ failure", "Manage Shock"),
    (["seizure", "tonic-clonic"], ["convulsions", "loss of consciousness"], "Seizure - tonic-clonic", "Protect patient, monitor airway, oxygen, transport", "Hypoxia, injury", "Seizure Care"),
    (["poisoning", "ingestion"], ["vomiting", "abdominal pain"], "Poisoning - Ingestion", "Identify poison, monitor airway, transport", "Organ failure, shock", "Default"),
    (["poisoning", "overdose"], ["confusion", "slow breathing"], "Poisoning - Drug Overdose", "Airway, oxygen, antidote (if available), transport", "Coma, respiratory arrest", "Administer Oxygen"),
    (["poisoning", "inhalation"], ["dizziness", "breathlessness"], "Poisoning - Inhalation (Toxic Gas)", "Remove exposure, give oxygen, transport", "Respiratory failure", "Administer Oxygen"),
    (["stroke", "ischemic"], ["facial droop", "arm weakness", "slurred speech"], "Stroke - Ischemic", "Oxygen, monitor vitals, rapid transport to stroke center", "Paralysis, brain damage", "Recovery Position"),
    (["stroke", "hemorrhagic"], ["sudden severe headache", "vomiting"], "Stroke - Hemorrhagic", "Airway, oxygen, elevate head, rapid transport", "Brain bleed, death", "Recovery Position"),
    (["stroke", "tia"], ["temporary weakness", "slurred speech"], "Stroke - TIA (Mini Stroke)", "Monitor, maintain airway, urgent hospital evaluation", "Recurrent stroke risk", "Recovery Position"),
    (["chest pain", "severe"], ["pain radiating to arm/jaw", "sweating"], "Acute Coronary Syndrome", "O₂, ECG monitoring, aspirin, cardiac support", "Myocardial infarction", "Administer Medication"),
    (["unconsciousness"], ["no response", "low pulse"], "Coma / Cardiac Arrest", "ABC check, O₂, recovery position", "Brain injury, cardiac arrest", "Start CPR"),
    (["bleeding", "severe"], ["continuous bleeding", "pallor"], "Hemorrhagic Shock", "Apply pressure, IV fluids, urgent transfer", "Shock, organ failure", "Manage Shock"),
    (["stroke"], ["slurred speech", "facial droop"], "Acute Stroke", "FAST test, O₂, rapid transport", "Brain ischemia, paralysis", "Recovery Position"),
    (["breathing difficulty", "severe"], ["cyanosis", "low spo2"], "Respiratory Distress", "O₂, airway management, monitor SpO₂", "Respiratory failure", "Administer Oxygen"),
    (["accident trauma", "major"], ["fractures", "bleeding"], "Multi-System Trauma", "Immobilize spine, airway, IV fluids", "Internal bleeding", "Immobilize Limb"),
    (["seizure", "ongoing"], ["convulsions >5 min"], "Neurological Emergency", "Protect from injury, O₂, IV access", "Status epilepticus", "Seizure Care"),
    (["poisoning", "severe"], ["vomiting", "confusion", "seizure"], "Toxicological Crisis", "Identify poison, airway, O₂, rapid transport", "Respiratory arrest, coma", "Administer Oxygen"),
    (["pregnancy", "bleeding"], ["vaginal bleeding", "dizziness"], "Obstetric Hemorrhage", "Left lateral position, O₂, transport fast", "Miscarriage, hemorrhage", "Direct Pressure"),
    (["abdominal pain", "severe"], ["guarding", "rigidity"], "GI / Internal Injury", "IV fluids, NPO, hospital transfer", "Peritonitis, internal bleeding", "Default"),
    (["chest pain", "mild"], ["localized pain", "tender ribs"], "Musculoskeletal Pain", "Reassure, rest", "Muscular pain", "Default"),
    (["fever", "high grade"], [">102°f", "chills"], "Infectious Fever", "Tepid sponge, fluids, antibiotics", "Sepsis, meningitis", "Default"),
    (["fever", "low grade"], ["99–101°f", "mild fatigue"], "Viral Infection", "Rest, fluids, paracetamol", "Viral infection", "Default"),
    (["bleeding", "minor"], ["small wound"], "Minor Injury", "Clean wound, antiseptic dressing", "Local infection", "Default"),
    (["seizure", "single"], ["short convulsion", "recovery"], "Isolated Seizure", "Protect from injury, monitor", "Epileptic event", "Seizure Care"),
    (["pregnancy", "labor"], ["regular contractions", "back pain"], "Active Labor", "Prepare delivery kit, monitor fetal movement", "Normal / preterm labor", "Default"),
    (["accident", "minor"], ["bruises", "abrasions"], "Minor Trauma", "Clean wound, apply dressing", "Local infection", "Default"),
    (["stroke", "tia"], ["temporary weakness"], "Mini Stroke", "FAST test, O₂, referral", "Major stroke risk", "Recovery Position"),
    (["unconsciousness", "fainting"], ["short loss of consciousness"], "Syncope", "Lay flat, check glucose", "Hypoglycemia, dehydration", "Recovery Position"),
    (["breathing difficulty", "asthma"], ["wheezing", "tight chest"], "Asthma Attack", "Sit upright, O₂, inhaler", "Asthma exacerbation", "Administer Oxygen"),
    (["poisoning", "mild"], ["nausea", "vomiting"], "Mild Toxicity", "Oral fluids, monitor", "GI irritation", "Default"),
    (["abdominal pain", "mild"], ["cramps", "bloating"], "GI Discomfort", "Fluids, rest", "Gastritis", "Default"),
    (["fever", "dengue suspect"], ["high fever", "rash", "joint pain"], "Dengue / Viral Hemorrhagic Fever", "IV fluids, O₂ if low BP", "Shock, dehydration", "Manage Shock"),
    (["accident trauma", "head injury"], ["bleeding from scalp", "vomiting"], "Head Trauma", "Immobilize head, O₂, rapid transfer", "Brain injury, internal bleed", "Immobilize Limb"),
    (["seizure", "postpartum"], ["convulsions after delivery"], "Postpartum Eclampsia", "Protect airway, MgSO₄, urgent transfer", "Eclampsia", "Seizure Care"),
    (["pregnancy", "high bp"], ["swelling", "headache", "blurred vision"], "Pregnancy Hypertension", "Monitor BP, left lateral, hospital transfer", "Pre-eclampsia", "Default"),
    (["chest pain", "anxiety"], ["fast breathing", "panic"], "Anxiety Episode", "Reassure, deep breathing", "Hyperventilation", "Default"),
    (["breathing difficulty", "copd"], ["chronic cough", "fatigue"], "COPD Exacerbation", "O₂ support, nebulization", "Hypoxia", "Administer Oxygen"),
    (["abdominal pain", "pregnancy"], ["cramping", "back pain"], "Labor Onset", "Monitor contractions, prepare for delivery", "Preterm labor", "Default"),
    (["bleeding", "nosebleed"], ["nasal bleeding"], "Epistaxis", "Pinch nose, tilt forward, ice", "Hypertension, local injury", "Direct Pressure"),
    (["stroke", "severe"], ["unconscious", "unequal pupils"], "Hemorrhagic Stroke", "O₂, rapid neuro referral", "Cerebral hemorrhage", "Recovery Position"),
    (["fever", "child"], ["crying", "hot skin"], "Pediatric Fever", "Tepid sponge, paracetamol", "Febrile seizure", "Default"),
    (["unconsciousness", "after seizure"], ["postictal confusion"], "Post-Seizure State", "O₂, airway check", "Recovery Position"),
    (["pregnancy", "normal"], ["mild back pain", "nausea"], "Normal Pregnancy", "Hydration, observation", "Stable", "Default"),
    (["accident trauma", "chest"], ["pain", "difficulty breathing"], "Chest Trauma", "Immobilize, O₂, urgent care", "Rib fracture, pneumothorax", "Immobilize Limb"),
    (["poisoning", "inhalation"], ["cough", "breathlessness"], "Inhalation Poisoning", "Remove from area, O₂", "Chemical pneumonitis", "Administer Oxygen"),
    (["abdominal pain", "child"], ["crying", "vomiting"], "Pediatric GI Emergency", "NPO, transport fast", "Appendicitis", "Default"),
    (["breathing difficulty", "allergy"], ["swelling", "rash", "low bp"], "Anaphylactic Shock", "Adrenaline, O₂, IV fluids", "Anaphylaxis", "Administer Oxygen"),
    (["seizure", "fever induced"], ["high fever", "jerking"], "Febrile Convulsion", "Tepid sponge, monitor", "Febrile seizure", "Seizure Care"),
    (["pregnancy", "postpartum bleeding"], ["heavy bleeding after delivery"], "Postpartum Hemorrhage", "Fundal massage, IV fluids, urgent transfer", "Shock, death", "Direct Pressure"),
]


clinical_knowledge_base = [{"primary_complaints": item[0], "secondary_signs": item[1], "Possible Medical Cause": item[2], "Immediate Action / Ambulance / Doctor Steps": item[3], "Possible Complications / What Might Happen": item[4]} for item in knowledge_base_source]

# --- Fallback COMPLAINT_TO_PROTOCOL dictionary ---
COMPLAINT_TO_PROTOCOL = {
"bleeding": "Direct Pressure", "breathing": "Administer Oxygen", "unconscious": "Recovery Position",
"cardiac": "Start CPR", "arrest": "Start CPR", "chest pain": "Administer Medication",
"heart attack": "Administer Medication", "fracture": "Immobilize Limb", "trauma": "Immobilize Limb",
"burn": "Cool Burns", "burns": "Cool Burns", "shock": "Manage Shock", "seizure": "Seizure Care",
"stroke": "Recovery Position", "poison": "Default", "accident": "Immobilize Limb", "fever": "Default",
"abdominal": "Default", "pregnancy": "Default", "allergy": "Administer Oxygen"
}

# --- Encryption (Bypassed) ---
def get_fernet_cipher():
    return None

def encrypt_data(text, cipher):
    return str(text) if pd.notna(text) else None

def decrypt_data(encrypted_text, cipher):
    return str(encrypted_text) if pd.notna(encrypted_text) else "N/A"


# --- Vitals Definitions ---
CORE_NUMERIC_VITALS = [
    'age', 'heart_rate_bpm', 'systolic_bp_mmHg', 'diastolic_bp_mmHg',
    'respiratory_rate_bpm', 'spo2_percent', 'temperature_c', 'gcs'
]

ADDITIONAL_NUMERIC_COLS = [
    'latitude', 'longitude', 'priority_level', 'gps_signal_strength',
    'eta_minutes', 'on_scene_duration'
]

DATETIME_COLS = [
    'timestamp',
    'pickup_time_IST',
    'arrival_at_hospital_time_IST'
]

LIST_LIKE_COLS = [
    'equipment_used', 'support_tools', 'medication_given', 'treatment_given'
]

ALL_NUMERIC_COLS = CORE_NUMERIC_VITALS + ADDITIONAL_NUMERIC_COLS

STANDARDIZATION_MAP_INVERTED = {
    'patient_id': ['patient_id', 'p_id', 'id'],
    'timestamp': ['call_timestamp', 'timestamp'],
    'ambulance_id': ['ambulance_id'],
    'city': ['city'],
    'latitude': ['latitude'],
    'longitude': ['longitude'],
    'age': ['age'],
    'gender': ['gender'],
    'chief_complaint': ['chief_complaint', 'chief complaint'],
    'priority_level': ['priority_level', 'priority level'],
    'heart_rate_bpm': ['heart_rate_bpm', 'heart_rate'],
    'systolic_bp_mmHg': ['systolic_bp_reading', 'systolic_bp_mmhg', 'systolic_bp'],
    'diastolic_bp_mmHg': ['diastolic_bp_reading', 'diastolic_bp_mmhg', 'diastolic_bp'],
    'respiratory_rate_bpm': ['respiratory_rate_bpm', 'respiratory_rate'],
    'spo2_percent': ['spo2_percent', 'spo2'],
    'temperature_c': ['temperature_c', 'temp'],
    'consciousness': ['consciousness'],
    'gcs': ['gcs'],
    'equipment_used': ['equipment_used'],
    'support_tools': ['support_tools'],
    'medication_given': ['medication_given'],
    'treatment_given': ['treatment_given', 'treatment given'],
    'destination_hospital': ['destination_hospital'],
    'gps_signal_strength': ['gps_signal_strength'],
    'connectivity': ['connectivity'],
    'eta_minutes': ['eta_minutes'],
    'on_scene_duration': ['on_scene_duration'],
    'pickup_time_IST': ['pickup_time_ist', 'pickup_time_IST'],
    'arrival_at_hospital_time_IST': ['arrival_at_hospital_time_ist', 'arrival_at_hospital_time_IST']
}

def robust_to_scalar_string(val):
    if isinstance(val, (pd.Series, pd.DataFrame)):
        return robust_to_scalar_string(val.iloc[0]) if not val.empty else None
    if pd.isna(val) or val is None:
        return None
    if isinstance(val, (list, tuple)):
        return robust_to_scalar_string(val[0]) if val else None
    if isinstance(val, dict):
        if 'value' in val:
            return robust_to_scalar_string(val['value'])
        return robust_to_scalar_string(list(val.values())[0]) if val else None
    return str(val)

def get_scalar_val(df_row, col_name, default_value=np.nan):
    if isinstance(df_row, pd.DataFrame) and not df_row.empty:
        row_series = df_row.iloc[0]
    elif isinstance(df_row, pd.Series):
        row_series = df_row
    else:
        return default_value

    if col_name not in row_series.index:
        return default_value

    val = row_series[col_name]
    if pd.isna(val) or val is None:
        return default_value

    if isinstance(val, (list, tuple)):
        val = val[0] if val else default_value
    elif isinstance(val, dict):
        val = val.get('value', list(val.values())[0]) if val else default_value

    numeric_val = pd.to_numeric(val, errors='coerce')
    return float(str(val).strip()) if pd.isna(numeric_val) else numeric_val

def get_scalar_string_val(df_row, col_name, default_value=""):
    if isinstance(df_row, pd.DataFrame) and not df_row.empty:
        row_series = df_row.iloc[0]
    elif isinstance(df_row, pd.Series):
        row_series = df_row
    else:
        return str(default_value)

    if col_name not in row_series.index:
        return str(default_value)

    val = row_series[col_name]
    if pd.isna(val) or val is None:
        return str(default_value)

    if isinstance(val, (list, tuple)):
        val = val[0] if val else default_value
    elif isinstance(val, dict):
        val = val.get('value', list(val.values())[0]) if val else default_value

    return str(val)


def standardize_dataframe_columns(df_input, standardization_map_inverted, critical_numeric_cols):
    if df_input.empty:
        return df_input

    df = df_input.copy()
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

    rename_dict = {}
    for standard_name, possible_variants in standardization_map_inverted.items():
        for variant in possible_variants:
            if variant in df.columns and variant != standard_name:
                rename_dict[variant] = standard_name
    
    if rename_dict:
        df.rename(columns=rename_dict, inplace=True)

    df = df.loc[:,~df.columns.duplicated()]

    target_patient_id_col = 'patient_id'
    if target_patient_id_col not in df.columns:
        df[target_patient_id_col] = [f"P_AUTOGEN_{i+1}" for i in range(len(df))]
    df[target_patient_id_col] = df[target_patient_id_col].apply(robust_to_scalar_string).astype(str)

    for col in critical_numeric_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    return df


# --- Data and Model Training ---
def generate_synthetic_dataset_if_needed(target_csv_path):
    num_unique_patients_to_generate = 5000
    records_per_patient_range = (5, 15)

    patient_ids = [f"P{i:04d}" for i in range(1, num_unique_patients_to_generate + 1)]
    random.shuffle(patient_ids)

    all_records = []
    for i, pid in enumerate(patient_ids):
        num_records_for_this_patient = random.randint(*records_per_patient_range)
        chosen_knowledge_item = random.choice(knowledge_base_source)
        primary_complaints, secondary_signs, _, _, _, ml_protocol_key = chosen_knowledge_item

        for _ in range(num_records_for_this_patient):
            base_record = {
                'patient_id': pid,
                'age': random.randint(20, 80), 'gender': random.choice(['Male', 'Female']),
                'heart_rate_bpm': random.randint(60, 100),
                'systolic_bp_mmHg': random.randint(100, 140), 'diastolic_bp_mmHg': random.randint(60, 90),
                'respiratory_rate_bpm': random.randint(14, 20), 'spo2_percent': random.randint(96, 99),
                'temperature_c': round(random.uniform(36.6, 37.4), 1), 'consciousness': 'Alert', 'gcs': 15,
                'timestamp': datetime.datetime.now() - datetime.timedelta(days=random.randint(0, 30), minutes=random.randint(0, 1440) + i),
                'ambulance_id': f'AMB{random.randint(100,999)}',
                'city': random.choice(['Mumbai', 'Delhi', 'Bangalore']),
                'latitude': round(random.uniform(18.9, 19.2), 6),
                'longitude': round(random.uniform(72.8, 73.0), 6),
                'priority_level': random.randint(1,4),
                'equipment_used': random.choice([['O2 mask'], ['BP cuff'], ['Stretcher', 'Monitor'], []]),
                'support_tools': random.choice([['Defibrillator'], ['Ventilator'], []]),
                'medication_given': random.choice([['Aspirin'], ['Nitroglycerin'], []]),
                'destination_hospital': random.choice(['City Hospital', 'General Hospital']),
                'gps_signal_strength': round(random.uniform(0.7, 1.0), 2),
                'connectivity': random.choice(['Excellent', 'Good', 'Fair', 'Poor']),
                'eta_minutes': random.randint(5, 30),
                'on_scene_duration': random.randint(10, 45),
                'pickup_time_IST': datetime.datetime.now() - datetime.timedelta(days=random.randint(0, 30), minutes=random.randint(0, 1440) + i + 10),
                'arrival_at_hospital_time_IST': datetime.datetime.now() - datetime.timedelta(days=random.randint(0, 30), minutes=random.randint(0, 1440) + i + 30),
            }
            complaint_parts = [random.choice(primary_complaints)]
            num_secondary = random.randint(0, len(secondary_signs))
            if num_secondary > 0:
                complaint_parts.extend(random.sample(secondary_signs, num_secondary))
            random.shuffle(complaint_parts)
            base_record['chief_complaint'] = ", ".join(complaint_parts)
            base_record['treatment_given'] = ml_protocol_key

            if "cardiac arrest" in primary_complaints:
                base_record.update({'heart_rate_bpm': 0, 'respiratory_rate_bpm': 0, 'consciousness': 'Unresponsive', 'gcs': 3, 'spo2_percent': random.randint(0, 40)})
            elif "sepsis" in primary_complaints:
                base_record.update({
                    'systolic_bp_mmHg': random.randint(90, 115),
                    'heart_rate_bpm': random.randint(90, 120),
                    'temperature_c': round(random.uniform(37.8, 39.5), 1),
                    'consciousness': random.choice(['Alert', 'Confused', 'Drowsy']),
                    'gcs': random.randint(10, 15)
                })
            elif any(p in primary_complaints for p in ["shock", "severe bleeding", "anaphylaxis"]):
                 base_record.update({
                    'systolic_bp_mmHg': random.randint(60, 85),
                    'heart_rate_bpm': random.randint(120, 160)
                })
            elif "hypoglycemia" in primary_complaints:
                base_record.update({
                    'consciousness': random.choice(['Alert', 'Drowsy', 'Confused']),
                    'gcs': random.randint(9, 15),
                    'heart_rate_bpm': random.randint(90, 115)
                })
            elif "mi" in primary_complaints or "severe chest pain" in primary_complaints:
                base_record.update({
                    'systolic_bp_mmHg': random.randint(90, 120),
                    'heart_rate_bpm': random.randint(90, 120)
                })

            all_records.append(base_record)

    df = pd.DataFrame(all_records)
    for col in LIST_LIKE_COLS:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: str(x) if isinstance(x, list) else x)
    for col in DATETIME_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str)

    df.to_csv(target_csv_path, index=False)


def train_models_if_needed():
    models_dir = './ml_models'
    model_file_exists = os.path.exists(os.path.join(models_dir, 'best_model.pkl'))
    raw_user_data_source_path = "ambulance_dataset_5000.csv"
    clean_data_file_path = "clean_ambulance_dataset.csv"

    if not os.path.exists(raw_user_data_source_path) and not os.path.exists(clean_data_file_path):
        generate_synthetic_dataset_if_needed(raw_user_data_source_path)

    if os.path.exists(raw_user_data_source_path) and \
       (not os.path.exists(clean_data_file_path) or 
        os.path.getmtime(raw_user_data_source_path) > os.path.getmtime(clean_data_file_path)):
        
        try:
            df_raw_from_file = pd.read_csv(raw_user_data_source_path)
            df_standardized = standardize_dataframe_columns(df_raw_from_file, STANDARDIZATION_MAP_INVERTED, CORE_NUMERIC_VITALS)

            expected_essential_cols = ['patient_id', 'gender'] + CORE_NUMERIC_VITALS + ['chief_complaint', 'treatment_given']
            missing_essential = [col for col in expected_essential_cols if col not in df_standardized.columns]
            if missing_essential:
                raise ValueError(f"Missing essential columns {missing_essential}")

            if 'timestamp' in df_standardized.columns:
                df_standardized['timestamp'] = pd.to_datetime(df_standardized['timestamp'], errors='coerce')
            
            if 'critical_status' not in df_standardized.columns:
                df_standardized['critical_status'] = np.select(
                    [(df_standardized['spo2_percent'] < 90) | (df_standardized['heart_rate_bpm'] > 130) | (df_standardized['systolic_bp_mmHg'] < 90) | (df_standardized['gcs'] <= 8),
                     (df_standardized['spo2_percent'] < 95) | (df_standardized['heart_rate_bpm'] > 100) | (df_standardized['systolic_bp_mmHg'] < 100)],
                    [2, 1], default=0)

            df_standardized.to_csv(clean_data_file_path, index=False)
        except Exception as e:
            st.error(f"Error during standardizing data: {e}")
            return False

    if not os.path.exists(clean_data_file_path):
        return False

    if model_file_exists:
        return True

    with st.spinner("Training ML Models..."):
        try:
            df = pd.read_csv(clean_data_file_path)
            numeric_features = CORE_NUMERIC_VITALS

            if 'critical_status' not in df.columns:
                 df['critical_status'] = np.select(
                    [(df['spo2_percent'] < 90) | (df['heart_rate_bpm'] > 130) | (df['systolic_bp_mmHg'] < 90) | (df['gcs'] <= 8),
                     (df['spo2_percent'] < 95) | (df['heart_rate_bpm'] > 100) | (df['systolic_bp_mmHg'] < 100)],
                    [2, 1], default=0)
            if 'treatment_given' not in df.columns:
                df['treatment_given'] = 'Default'

            df.dropna(subset=numeric_features + ['chief_complaint', 'treatment_given', 'critical_status'], inplace=True)
            if df.empty:
                raise ValueError("DataFrame is empty after dropping nan")

            X_status = df[numeric_features]; y_status = df['critical_status']
            X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_status, y_status, test_size=0.2, random_state=42, stratify=y_status)
            scaler = StandardScaler().fit(X_train_s)
            status_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(scaler.transform(X_train_s), y_train_s)
            
            X_treat = df[numeric_features + ['chief_complaint']]; y_treat = df['treatment_given']
            preprocessor = ColumnTransformer(transformers=[('num', StandardScaler(), numeric_features), ('text', TfidfVectorizer(stop_words='english', min_df=2), 'chief_complaint')])
            treatment_model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced'))])
            treatment_model.fit(X_treat, y_treat)

            os.makedirs(models_dir, exist_ok=True)
            joblib.dump(status_model, os.path.join(models_dir, 'best_model.pkl'))
            joblib.dump(treatment_model, os.path.join(models_dir, 'treatment_prediction_model.pkl'))
            joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
            joblib.dump(numeric_features, os.path.join(models_dir, 'feature_cols.pkl'))
            st.success("AI models trained successfully!")
            time.sleep(3); st.rerun()
            return True
        except Exception as e:
            st.error(f"Failed to train models: {e}")
            return False


@st.cache_resource
def load_models_and_scaler():
    try:
        return {
            'status': joblib.load('./ml_models/best_model.pkl'),
            'treatment': joblib.load('./ml_models/treatment_prediction_model.pkl'),
            'scaler': joblib.load('./ml_models/scaler.pkl'),
            'numeric_cols': joblib.load('./ml_models/feature_cols.pkl')
        }
    except Exception as e:
        st.error(f"Failed to load models: {e}")
        return None


@st.cache_data(ttl=10)
def load_data_and_references():
    firebase_app_auth = initialize_firebase()
    if firebase_app_auth is None:
        return pd.DataFrame(), 0, 0

    try:
        firebase_config = dict(st.secrets["firebase_config"])
        full_pyrebase_app = pyrebase.initialize_app(firebase_config)
        db_ref = full_pyrebase_app.database()
    except Exception as e:
        return pd.DataFrame(), 0, 0

    df_firebase = pd.DataFrame()

    try:
        firebase_snapshot = db_ref.child("patients").get()
        firebase_records = []
        if firebase_snapshot.val():
            raw_firebase_dict = firebase_snapshot.val()
            for patient_key, patient_data_dict in raw_firebase_dict.items():
                if isinstance(patient_data_dict, dict):
                    patient_data_dict['patient_id'] = patient_key 
                    firebase_records.append(patient_data_dict)

            if firebase_records:
                df_firebase = pd.DataFrame(firebase_records)
                df_firebase['data_source'] = 'Firebase'

    except Exception as e:
        df_firebase = pd.DataFrame()

    clean_data_file_path = "clean_ambulance_dataset.csv"
    df_clean_local = pd.DataFrame()

    if os.path.exists(clean_data_file_path):
        try:
            df_clean_local = pd.read_csv(clean_data_file_path)
            df_clean_local['data_source'] = 'Local_Clean_CSV'
        except Exception:
            df_clean_local = pd.DataFrame()

    df_combined_raw = pd.concat([df_clean_local, df_firebase], ignore_index=True)
    if df_combined_raw.empty:
        return pd.DataFrame(), 0, 0

    df = standardize_dataframe_columns(df_combined_raw.copy(), STANDARDIZATION_MAP_INVERTED, CORE_NUMERIC_VITALS)
    
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    if 'patient_id' in df.columns:
        df['patient_id'] = df['patient_id'].astype(str)
    else:
        return pd.DataFrame(), 0, 0

    if 'encrypted_chief_complaint' in df.columns:
        df.drop(columns=['encrypted_chief_complaint'], inplace=True, errors='ignore')

    if 'chief_complaint' not in df.columns:
        df['chief_complaint'] = 'No chief complaint recorded'
    else:
        df['chief_complaint'] = df['chief_complaint'].astype(str).replace(['', 'nan', 'None'], 'No chief complaint recorded').fillna('No chief complaint recorded')
    
    for col in CORE_NUMERIC_VITALS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    avg_hr = pd.to_numeric(df.get('heart_rate_bpm'), errors='coerce').mean()
    avg_spo2 = pd.to_numeric(df.get('spo2_percent'), errors='coerce').mean()
    
    return df, avg_hr, avg_spo2

def _classify_status_logic(hr, spo2, sbp, gcs, consciousness_val):
    audit_findings = []
    status_category = "Normal"
    priority_level = 0

    # ✅ Safe conversion + defaults
    try:
        hr = float(hr)
    except:
        hr = 75

    try:
        spo2 = float(spo2)
    except:
        spo2 = 98

    try:
        sbp = float(sbp)
    except:
        sbp = 120

    try:
        gcs = float(gcs)
        if gcs == 0:  # 🔥 FIX: avoid false CRITICAL
            gcs = 15
    except:
        gcs = 15

    consciousness = str(consciousness_val).lower()

    # 🔴 CRITICAL
    if (
        spo2 < 90 or
        hr < 50 or hr > 130 or
        sbp < 90 or sbp > 180 or
        gcs <= 8 or
        "unconscious" in consciousness
    ):
        status_category = "Critical"
        priority_level = 2

        if spo2 < 90:
            audit_findings.append({'severity': 2, 'message': 'Critical: Severe Hypoxia (SpO₂ < 90%)', 'short': 'Critically Low SpO₂'})
        if hr < 50:
            audit_findings.append({'severity': 2, 'message': 'Critical: Severe Bradycardia (HR < 50)', 'short': 'Critically Low HR'})
        if hr > 130:
            audit_findings.append({'severity': 2, 'message': 'Critical: Extreme Tachycardia (HR > 130)', 'short': 'Critically High HR'})
        if sbp < 90:
            audit_findings.append({'severity': 2, 'message': 'Critical: Severe Hypotension (SBP < 90)', 'short': 'Critically Low BP'})
        if sbp > 180:
            audit_findings.append({'severity': 2, 'message': 'Critical: Hypertensive Crisis (SBP > 180)', 'short': 'Hypertensive Crisis'})
        if gcs <= 8:
            audit_findings.append({'severity': 2, 'message': 'Critical: Severely Impaired Consciousness (GCS ≤ 8)', 'short': 'Critically Low GCS'})
        if "unconscious" in consciousness:
            audit_findings.append({'severity': 2, 'message': 'Critical: Patient Unconscious', 'short': 'Unconscious'})

    # 🟠 WARNING
    elif (
        (90 <= spo2 <= 94) or
        (50 <= hr <= 59 or 101 <= hr <= 120) or
        (90 <= sbp <= 99 or 141 <= sbp <= 160) or
        (9 <= gcs <= 12) or
        ("drowsy" in consciousness or "confused" in consciousness)
    ):
        status_category = "Warning"
        priority_level = 1

        if 90 <= spo2 <= 94:
            audit_findings.append({'severity': 1, 'message': 'Warning: Mild Hypoxia (SpO₂ 90-94%)', 'short': 'Low SpO₂'})
        if 50 <= hr <= 59:
            audit_findings.append({'severity': 1, 'message': 'Warning: Mild Bradycardia (HR 50-59)', 'short': 'Low HR'})
        if 101 <= hr <= 120:
            audit_findings.append({'severity': 1, 'message': 'Warning: Mild Tachycardia (HR 101-120)', 'short': 'High HR'})
        if 90 <= sbp <= 99:
            audit_findings.append({'severity': 1, 'message': 'Warning: Low BP (SBP 90-99)', 'short': 'Low BP'})
        if 141 <= sbp <= 160:
            audit_findings.append({'severity': 1, 'message': 'Warning: High BP (SBP 141-160)', 'short': 'High BP'})
        if 9 <= gcs <= 12:
            audit_findings.append({'severity': 1, 'message': 'Warning: Moderate Consciousness Impairment (GCS 9-12)', 'short': 'Low GCS'})
        if "drowsy" in consciousness or "confused" in consciousness:
            audit_findings.append({'severity': 1, 'message': 'Warning: Patient Drowsy/Confused', 'short': 'Drowsy/Confused'})

    # 🟢 NORMAL
    else:
        status_category = "Normal"
        priority_level = 0
        audit_findings.append({'severity': 0, 'message': 'All vitals stable.', 'short': 'Stable'})

    return status_category, priority_level, audit_findings

def get_semantic_info(row_for_model, models):
    numeric_cols = models['numeric_cols']
    default_return = ("Error", "Data Error", "grey", "N/A", 2, "Unknown", "grey", 0, 0, 0, 0, 0, 0, [])

    if isinstance(row_for_model, pd.Series):
        row_for_model = pd.DataFrame([row_for_model])
    elif not isinstance(row_for_model, pd.DataFrame) or row_for_model.empty:
        return default_return

    missing_cols_in_row = [col for col in numeric_cols if col not in row_for_model.columns]
    if missing_cols_in_row:
        return default_return

    hr = get_scalar_val(row_for_model, 'heart_rate_bpm')
    spo2 = get_scalar_val(row_for_model, 'spo2_percent')
    sbp = get_scalar_val(row_for_model, 'systolic_bp_mmHg')
    dbp = get_scalar_val(row_for_model, 'diastolic_bp_mmHg')
    rr = get_scalar_val(row_for_model, 'respiratory_rate_bpm')
    temp = get_scalar_val(row_for_model, 'temperature_c')
    gcs_val = get_scalar_val(row_for_model, 'gcs')
    age_val = get_scalar_val(row_for_model, 'age')
    
    consciousness_val_raw = get_scalar_string_val(row_for_model, 'consciousness', default_value='alert').lower()
    chief_complaint_val = get_scalar_string_val(row_for_model, 'chief_complaint', default_value='no chief complaint recorded')

    hr, spo2, sbp, dbp, rr, temp, gcs_val, age_val = [val if pd.notna(val) else 0 for val in [hr, spo2, sbp, dbp, rr, temp, gcs_val, age_val]]

    all_features_data = {
        'age': age_val, 'heart_rate_bpm': hr, 'systolic_bp_mmHg': sbp, 'diastolic_bp_mmHg': dbp,
        'respiratory_rate_bpm': rr, 'spo2_percent': spo2, 'temperature_c': temp, 'gcs': gcs_val,
        'chief_complaint': chief_complaint_val
    }
    model_input_data = pd.DataFrame([all_features_data])

    expected_feature_order = numeric_cols + ['chief_complaint']
    model_input_data = model_input_data[expected_feature_order]

    ai_treatment = models['treatment'].predict(model_input_data)[0]

    status_category, priority_level, audit_findings = _classify_status_logic(hr, spo2, sbp, gcs_val, consciousness_val_raw)

    alert_messages = sorted([f['message'] for f in audit_findings], key=lambda x: x.split(': ')[0], reverse=True)
    alert_display = " | ".join(alert_messages) if alert_messages else "All vitals stable."
    short_alerts_display = [f['short'] for f in audit_findings]

    color = {"Critical": "#D9534F", "Warning": "#F0AD4E", "Normal": "#5CB85C"}.get(status_category, "grey")

    consciousness_state, consciousness_color = ("Alert", "#5CB85C")
    if priority_level == 2 and ("unconscious" in consciousness_val_raw or "unresponsive" in consciousness_val_raw):
        consciousness_state, consciousness_color = ("Unconscious", "#D9534F")
    elif priority_level == 1 and ("drowsy" in consciousness_val_raw or "confused" in consciousness_val_raw):
        consciousness_state, consciousness_color = ("Drowsy/Confused", "#F0AD4E")

    NORMAL_HR, NORMAL_SPO2, NORMAL_TEMP = 80, 97, 37.0
    hr_delta_val = hr - NORMAL_HR
    spo2_delta_val = spo2 - NORMAL_SPO2
    temp_delta_val = temp - NORMAL_TEMP

    return status_category, alert_display, color, ai_treatment, priority_level, consciousness_state, consciousness_color, hr, spo2, temp, hr_delta_val, spo2_delta_val, temp_delta_val, short_alerts_display


def get_clinical_insights(patient_row, models_for_insights):
    complaint = get_scalar_string_val(patient_row, 'chief_complaint', default_value='no chief complaint recorded').lower()
    consciousness = get_scalar_string_val(patient_row, 'consciousness', default_value='alert').lower()

    hr = get_scalar_val(patient_row, 'heart_rate_bpm')
    sys_bp = get_scalar_val(patient_row, 'systolic_bp_mmHg')
    gcs_score = get_scalar_val(patient_row, 'gcs')
    temp_c = get_scalar_val(patient_row, 'temperature_c')

    hr, sys_bp, gcs_score, temp_c = [val if pd.notna(val) else 0 for val in [hr, sys_bp, gcs_score, temp_c]]

    is_low_gcs = gcs_score <= 8
    is_unconscious = 'unresponsive' in consciousness or 'unconscious' in complaint or is_low_gcs
    is_low_bp = sys_bp < 90
    is_high_hr = hr > 100
    is_high_temp = temp_c > 38.0

    ROOT_CAUSE_KEYWORDS = ["bleeding", "hemorrhage", "trauma", "fracture", "accident", "chest pain", "mi", "heart attack", "cardiac arrest", "burn", "burns", "seizure", "stroke", "poisoning", "overdose", "pregnancy", "allergy"]
    scored_rules = []
    patient_has_root_cause_keyword = any(keyword in complaint for keyword in ROOT_CAUSE_KEYWORDS)

    for rule in clinical_knowledge_base:
        primary_text_score, secondary_text_score, vitals_score, root_cause_bonus = 0, 0, 0, 0
        matched_symptoms = []

        for p_complaint in rule["primary_complaints"]:
            if p_complaint in complaint: primary_text_score += 10; matched_symptoms.append(p_complaint.title())
        for s_sign in rule["secondary_signs"]:
            if s_sign in complaint: secondary_text_score += 2; matched_symptoms.append(s_sign.title())

        if is_unconscious and any(s in rule["secondary_signs"] for s in ["unconscious", "confusion", "no response"]): vitals_score += 3; matched_symptoms.append("Unconscious/Confused")
        if is_low_bp and "low bp" in rule["secondary_signs"]: vitals_score += 3; matched_symptoms.append("Low BP")
        if is_high_hr and any(s in rule["secondary_signs"] for s in ["fast hr", "rapid pulse"]): vitals_score += 3; matched_symptoms.append("High HR")
        if is_high_temp and any(s in rule["secondary_signs"] for s in ["fever", "high temp"]): vitals_score += 3; matched_symptoms.append("Fever")

        if patient_has_root_cause_keyword and primary_text_score > 0 and any(p in ROOT_CAUSE_KEYWORDS for p in rule["primary_complaints"]):
            root_cause_bonus = 50

        total_score = primary_text_score + secondary_text_score + vitals_score + root_cause_bonus

        if total_score > 0:
            insight_data = rule.copy()
            insight_data["Patient Signs / Symptoms Matched"] = ", ".join(list(set(matched_symptoms))) if matched_symptoms else "Based on Chief Complaint"
            scored_rules.append({"score": total_score, "insight": insight_data})

    sorted_insights = sorted(scored_rules, key=lambda x: x['score'], reverse=True)
    return [item['insight'] for item in sorted_insights[:3]]


@st.cache_data(ttl=60 * 5)
def _get_latest_patient_semantic_info_for_report(patient_id, latest_row_tuple, _models):
    latest_row_dict = latest_row_tuple[2]
    row_series = pd.Series(latest_row_dict)
    return get_semantic_info(row_series, _models)

@st.cache_data(ttl=60 * 5)
def _get_latest_patient_clinical_insights_for_report(patient_id, latest_row_tuple, _models):
    latest_row_dict = latest_row_tuple[2]
    row_series = pd.Series(latest_row_dict)
    return get_clinical_insights(row_series, _models)


def generate_patient_report(df_full, models, cipher):
    st.subheader("Comprehensive Patient Report")
    st.markdown("---")

    col_date_range, col_status = st.columns([1, 2])
    with col_date_range:
        time_range_options = {"Last 24 Hours": "24h", "Last Week": "1w", "Last Month": "1m", "All Time": "all"}
        selected_range_key = st.selectbox("Select Time Range", list(time_range_options.keys()), key="report_time_range")
        selected_range_value = time_range_options[selected_range_key]

        now = datetime.datetime.now()
        report_start_time = None

        if selected_range_value == "24h":
            report_start_time = now - datetime.timedelta(hours=24)
        elif selected_range_value == "1w":
            report_start_time = now - datetime.timedelta(weeks=1)
        elif selected_range_value == "1m":
            report_start_time = now - datetime.timedelta(days=30)

    with col_status:
        status_filter_options = ["Normal", "Warning", "Critical"]
        status_filter = st.multiselect("Filter by AI Status", options=status_filter_options, default=status_filter_options, key="report_status_filter")

    search_query = st.text_input("Search Patient Report (ID, Complaint, Status, Insight, Treatment, Alerts)", "", key="report_search_query").lower()

    if df_full.empty:
        st.info("No patient data available to generate a report.")
        return

    report_summary_data = []
    df_filtered_by_time = df_full.copy()
    if 'timestamp' in df_filtered_by_time.columns:
        df_filtered_by_time['timestamp'] = pd.to_datetime(df_filtered_by_time['timestamp'], errors='coerce')
        if report_start_time is not None:
            df_filtered_by_time = df_filtered_by_time[df_filtered_by_time['timestamp'] >= report_start_time]

    unique_pids_after_time_filter = df_filtered_by_time['patient_id'].unique()

    if not unique_pids_after_time_filter.any():
        st.info("No unique patient IDs found in the dataset for the selected time range.")
        return
    
    with st.spinner("Generating patient report..."):
        for pid in unique_pids_after_time_filter:
            patient_df_all_records = df_filtered_by_time[df_filtered_by_time['patient_id'] == pid].reset_index(drop=True)

            if patient_df_all_records.empty:
                continue

            latest_row = patient_df_all_records.iloc[[len(patient_df_all_records) - 1]].squeeze()
            cache_key_row_data = {col: latest_row[col] for col in CORE_NUMERIC_VITALS + ['chief_complaint', 'consciousness', 'gender', 'age']}
            latest_row_cache_key = (pid, latest_row.get('timestamp', 'N/A'), cache_key_row_data)

            status, alert, color, ai_treatment, priority, cons_state, cons_color, hr, spo2, temp, hr_delta, spo2_delta, temp_delta, short_alerts = \
                _get_latest_patient_semantic_info_for_report(pid, latest_row_cache_key, _models=models)

            insights_data = _get_latest_patient_clinical_insights_for_report(pid, latest_row_cache_key, _models=models)
            top_insight = insights_data[0]['Possible Medical Cause'] if insights_data else 'N/A'

            chief_complaint_for_display = get_scalar_string_val(latest_row, 'chief_complaint')

            systolic_bp = get_scalar_val(latest_row, 'systolic_bp_mmHg')
            diastolic_bp = get_scalar_val(latest_row, 'diastolic_bp_mmHg')
            resp_rate = get_scalar_val(latest_row, 'respiratory_rate_bpm')

            systolic_bp = int(systolic_bp) if pd.notna(systolic_bp) else 0
            diastolic_bp = int(diastolic_bp) if pd.notna(diastolic_bp) else 0
            resp_rate = int(resp_rate) if pd.notna(resp_rate) else 0

            report_summary_data.append({
                'Patient ID': pid,
                'Age': int(get_scalar_val(latest_row, 'age')) if pd.notna(get_scalar_val(latest_row, 'age')) else 0,
                'Gender': latest_row['gender'],
                'Chief Complaint': chief_complaint_for_display,
                'Heart Rate (bpm)': int(hr),
                'SpO₂ (%)': int(spo2),
                'BP (Systolic/Diastolic)': f"{systolic_bp}/{diastolic_bp}",
                'Resp. Rate (bpm)': resp_rate,
                'Temp (°C)': temp,
                'Consciousness': cons_state,
                'AI Status': status,
                'AI Suggested Action': ai_treatment,
                'Top Insight': top_insight,
                'Alerts': ", ".join(short_alerts) if short_alerts else "None",
                'Timestamp': latest_row['timestamp']
            })

    report_summary_df = pd.DataFrame(report_summary_data)
    
    if not report_summary_df.empty:
        report_summary_df['Timestamp'] = pd.to_datetime(report_summary_df['Timestamp'], errors='coerce')
        report_summary_df.sort_values(by=['Patient ID', 'Timestamp'], ascending=True, inplace=True)
        report_summary_df = report_summary_df.groupby('Patient ID').tail(1).reset_index(drop=True)

    filtered_report_df = report_summary_df.copy()

    if status_filter:
        filtered_report_df = filtered_report_df[filtered_report_df['AI Status'].isin(status_filter)]

    if search_query:
        filtered_report_df = filtered_report_df[
            filtered_report_df.apply(lambda row:
                search_query in str(row['Patient ID']).lower() or
                search_query in str(row['Chief Complaint']).lower() or
                search_query in str(row['AI Status']).lower() or
                search_query in str(row['Top Insight']).lower() or
                search_query in str(row['AI Suggested Action']).lower() or
                search_query in str(row['Alerts']).lower(), axis=1
            )
        ]

    if filtered_report_df.empty:
        st.info(f"No patients match your applied filters and search query.")
        return
    else:
        st.info(f"Displaying **{len(filtered_report_df)}** patients matching your criteria.")

    display_cols = [col for col in filtered_report_df.columns if col != 'Timestamp']
    st.markdown("#### Summary of All Patients:")
    st.dataframe(filtered_report_df[display_cols].style.background_gradient(
        subset=['Heart Rate (bpm)', 'SpO₂ (%)', 'Temp (°C)'], cmap='RdYlGn_r'
    ).applymap(
        lambda x: f"background-color: {'#D9534F' if 'Critical' in str(x) else '#F0AD4E' if 'Warning' in str(x) else ''}",
        subset=['AI Status']
    ), use_container_width=True)


def _render_live_feed_cards(df_full, models, cipher, selected_patients, on_view_details_click_callback):
    if not selected_patients:
        st.info("Please select at least one patient from the sidebar to begin the live feed.")
        st.session_state.patient_data = []
        return

    with st.container(border=False):
        st.subheader(f"Live Feed (Time Step: {st.session_state.time_step})")

        current_step_data = []
        max_len_across_selected = 0

        for pid in selected_patients:
            patient_df_all_records = df_full[df_full['patient_id'] == pid].reset_index(drop=True)
            if patient_df_all_records.empty:
                continue
            if len(patient_df_all_records) > max_len_across_selected:
                max_len_across_selected = len(patient_df_all_records)

        for pid in selected_patients:
            patient_df_all_records = df_full[df_full['patient_id'] == pid].reset_index(drop=True)

            if len(patient_df_all_records) > 0:
                current_index = min(st.session_state.time_step, len(patient_df_all_records) - 1)
                current_row_original = patient_df_all_records.iloc[[current_index]]
                model_row = current_row_original.copy()

                status, alert, color, ai_treatment, priority, cons_state, cons_color, hr, spo2, temp, hr_delta, spo2_delta, temp_delta, short_alerts = get_semantic_info(model_row, models)
                chief_complaint_for_display = get_scalar_string_val(model_row, 'chief_complaint')

                current_step_data.append({
                    'pid': pid, 'original_row': current_row_original, 'status': status, 'alert': alert, 'short_alerts': short_alerts,
                    'color': color, 'insights': get_clinical_insights(model_row, models), 'ai_treatment': ai_treatment, 'priority': priority,
                    'consciousness_state': cons_state, 'consciousness_color': cons_color,
                    'hr': hr, 'spo2': spo2, 'temp_c': temp,
                    'hr_delta_val': hr_delta, 'spo2_delta_val': spo2_delta, 'temp_delta_val': temp_delta,
                    'decrypted_chief_complaint': chief_complaint_for_display
                })

        st.session_state.patient_data = sorted(current_step_data, key=lambda x: x['priority'], reverse=True)

        if st.session_state.patient_data:
            cols = st.columns(min(len(st.session_state.patient_data), 4))
            for i, data in enumerate(st.session_state.patient_data):
                with cols[i % 4]:
                    st.markdown(f'<div class="patient-card">', unsafe_allow_html=True)

                    st.markdown(f"""
                        <div class="card-header card-header-{data['status'].lower()}">
                            <span>Patient: {data['pid']}</span>
                            <span>{data['status']}</span>
                        </div>
                    """, unsafe_allow_html=True)

                    if data['status'] == 'Error':
                        st.error(f"{data['alert']}")
                    else:
                        st.markdown(f'<div class="card-body">', unsafe_allow_html=True)
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.markdown(f"""
                            <div class="metric-container">
                                <div class="metric-label">❤️ Heart Rate</div>
                                <div class="metric-value">{int(data['hr'])} <span style="font-size: 1rem;">bpm</span></div>
                                <div class="metric-delta {'delta-up' if data['hr_delta_val'] > 0 else 'delta-down'}">
                                    {'↑' if data['hr_delta_val'] > 0 else '↓'} {abs(data['hr_delta_val']):.0f}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        with c2:
                            st.markdown(f"""
                            <div class="metric-container">
                                <div class="metric-label">💨 SpO₂</div>
                                <div class="metric-value">{int(data['spo2'])} <span style="font-size: 1rem;">%</span></div>
                                <div class="metric-delta {'delta-up' if data['spo2_delta_val'] > 0 else 'delta-down'}">
                                    {'↑' if data['spo2_delta_val'] > 0 else '↓'} {abs(data['spo2_delta_val']):.0f}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        with c3:
                            st.markdown(f"""
                            <div class="metric-container">
                                <div class="metric-label">🌡️ Temp</div>
                                <div class="metric-value">{data['temp_c']:.1f} <span style="font-size: 1rem;">°C</span></div>
                                <div class="metric-delta {'delta-up' if data['temp_delta_val'] > 0.5 else 'delta-down'}">
                                    {'↑' if data['temp_delta_val'] > 0 else '↓'} {abs(data['temp_delta_val']):.1f}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
                        st.markdown(f"<span class='detail-label'>🧠 Consciousness:</span> <span class='detail-value-{data['consciousness_state'].lower().replace('/', '')}'>{data['consciousness_state']}</span>", unsafe_allow_html=True)

                        alert_list_html = "".join([f"<li>{a}</li>" for a in data['short_alerts']]) if data['short_alerts'] else "<li>All Vitals Stable</li>"
                        st.markdown(f"<div class='detail-label'>🚨 Alerts:</div><div class='alert-list'><ul>{alert_list_html}</ul></div>", unsafe_allow_html=True)

                        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
                        top_cause = data['insights'][0]['Possible Medical Cause'] if data['insights'] else "Awaiting Data..."
                        st.markdown(f"<span class='detail-label'>🔬 Possible Cause:</span> {top_cause}", unsafe_allow_html=True)
                        st.markdown(f"<span class='detail-label'>💡 Suggested Action:</span> <span class='suggested-action'>`{data['ai_treatment']}`</span>", unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)

                    st.button("View Full Details", key=f"details_live_{data['pid']}", on_click=lambda p=data['pid']: on_view_details_click_callback(p))
                    st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.run_simulation:
            if st.session_state.time_step < max_len_across_selected:
                st.session_state.time_step += 1
                time.sleep(3)
                st.rerun()
            else:
                st.session_state.run_simulation = False


def display_single_patient_full_details(df_full, models, cipher, pid_to_show):
    st.markdown("---")
    st.subheader(f"Full Details for Patient {pid_to_show}")

    patient_full_data = df_full[df_full['patient_id'] == pid_to_show].reset_index(drop=True)

    if patient_full_data.empty:
        st.warning(f"No data found for Patient {pid_to_show}.")
        if st.button("⬅️ Back to Live Feed", key="back_from_details_empty_button"):
            st.session_state.show_details_for_pid = None
            st.rerun()
        return

    latest_row_model = patient_full_data.iloc[[len(patient_full_data) - 1]].squeeze()
    status, alert, color, ai_treatment, priority, cons_state, cons_color, hr, spo2, temp, hr_delta, spo2_delta, temp_delta, short_alerts = get_semantic_info(latest_row_model, models)
    insights = get_clinical_insights(latest_row_model, models)

    st.markdown(f'<div style="border: 1px solid {color}; border-left: 5px solid {color}; padding: 10px; border-radius: 5px; background-color: #262730; margin-bottom: 15px;"><b>🚨 Clinical Audit Details (Latest):</b><br>{alert}</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("📋 Full Patient Record History")
        with st.container(border=True):
            display_df = patient_full_data.copy()
            
            if 'chief_complaint' in display_df.columns:
                 display_df.rename(columns={'chief_complaint': 'Chief Complaint'}, inplace=True)

            if 'encrypted_chief_complaint' in display_df.columns:
                display_df.drop(columns=['encrypted_chief_complaint'], inplace=True, errors='ignore')

            if 'patient_id' in display_df.columns:
                display_df.rename(columns={'patient_id': 'Patient ID'}, inplace=True)
            
            if 'timestamp' in display_df.columns:
                display_df['Timestamp'] = pd.to_datetime(display_df['timestamp'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
            
            for col in ['pickup_time_IST', 'arrival_at_hospital_time_IST']:
                if col in display_df.columns:
                    display_df[col] = pd.to_datetime(display_df[col], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')

            st.dataframe(display_df, use_container_width=True)

        st.subheader("🔬 Prioritized Clinical Insights (Latest)")
        with st.container(border=True):
            if not insights: 
                st.info("No clinical insights match the current condition.")
            else:
                for i, insight in enumerate(insights):
                    st.markdown(f"**Possible Cause:** {insight['Possible Medical Cause']}<br>**Matched Symptoms:** {insight['Patient Signs / Symptoms Matched']}<br>**Immediate Action:** {insight['Immediate Action / Ambulance / Doctor Steps']}<br>**Possible Complications:** {insight['Possible Complications / What Might Happen']}", unsafe_allow_html=True)
                    if i < len(insights) - 1: st.divider()
    with right:
        st.subheader("🚑 Emergency Protocols (Latest)")
        with st.container(border=True):
            st.markdown(f"**AI Suggested Action:**")
            st.markdown(f"<span class='suggested-action'>`{ai_treatment}`</span>", unsafe_allow_html=True)
            st.divider()

            display_chief_complaint = get_scalar_string_val(latest_row_model, 'chief_complaint').lower()
            relevant_keys = {p for k, p in COMPLAINT_TO_PROTOCOL.items() if k in display_chief_complaint}
            if ai_treatment in PROTOCOLS: relevant_keys.add(ai_treatment)

            if not relevant_keys:
                st.info("No specific protocols match. Displaying default care protocol.")
                st.markdown(PROTOCOLS["Default"])
            else:
                st.markdown("**Relevant Protocols for Reference:**")
                for key in sorted(list(relevant_keys)):
                    expander_title = PROTOCOLS[key].splitlines()[0].strip() if PROTOCOLS[key].splitlines() else key
                    with st.expander(f"View Protocol: {expander_title}", expanded=(key==ai_treatment)):
                        st.markdown(PROTOCOLS[key])

    if st.button("⬅️ Back to Live Feed", key="back_from_details_button"):
        st.session_state.show_details_for_pid = None
        st.session_state.run_simulation = False
        st.rerun()


def main_dashboard():
    if 'run_simulation' not in st.session_state: st.session_state.run_simulation = False
    if 'time_step' not in st.session_state: st.session_state.time_step = 0
    if 'patient_data' not in st.session_state: st.session_state.patient_data = []
    if 'show_details_for_pid' not in st.session_state: st.session_state.show_details_for_pid = None
    if 'show_report' not in st.session_state: st.session_state.show_report = False

    def set_details_and_stop_simulation(pid):
        st.session_state.show_details_for_pid = pid
        st.session_state.run_simulation = False
        st.session_state.show_report = False
        st.rerun()

    models_are_ready = train_models_if_needed()
    if not models_are_ready:
        st.error("Models could not be loaded or trained. Application cannot proceed.")
        st.stop()

    models = load_models_and_scaler()
    if models is None:
        st.error("🚨 CRITICAL ERROR: Failed to load models.")
        st.stop()

    df_full, _, _ = load_data_and_references()

    if df_full is None or df_full.empty:
        st.error("🚨 CRITICAL ERROR: Failed to load dataset."); st.stop()

    st.title("🚑 Smart Ambulance - Clinical Decision Support")

    with st.sidebar:
        st.title("Dashboard Controls")

        with st.popover("👤 Profile & Actions", use_container_width=True, key="profile_actions_popover"):
            st.markdown(f"**Logged in as:**\n`{st.session_state.get('user_email', 'Not logged in')}`")
            st.divider()
            if st.button("Logout", key="sidebar_logout_button", use_container_width=True, type="primary"):
                for key in list(st.session_state.keys()):
                    if key not in ['theme.base']:
                        del st.session_state[key]
                st.rerun()

        st.divider()

        df_full['patient_id'] = df_full['patient_id'].astype(str)
        patient_options = sorted(df_full['patient_id'].unique())

        default_pids_from_image = ['P0001', 'P0002', 'P0003', 'P0004']
        initial_selection = [pid for pid in default_pids_from_image if pid in patient_options]
        if not initial_selection and len(patient_options) >= 4:
            initial_selection = patient_options[:4]
        
        selected_patients = st.multiselect("Select Patients", options=patient_options, default=initial_selection, key="patient_multiselect")

        st.subheader("Simulation Control")
        if st.button("Start / Restart Live Feed", key="start_restart_feed_button", type="secondary", use_container_width=True):
            st.session_state.run_simulation = True
            st.session_state.time_step = 0
            st.session_state.show_report = False
            st.session_state.show_details_for_pid = None
            st.session_state.patient_data = []
            st.cache_data.clear()
            st.rerun()
            
        if st.button("Stop Live Feed", key="stop_live_feed_button", use_container_width=True):
            st.session_state.run_simulation = False
            st.rerun()

        st.divider()
        if st.button("Generate Patient Report", key="generate_report_button", type="primary", use_container_width=True):
            st.session_state.show_report = True
            st.session_state.run_simulation = False
            st.session_state.show_details_for_pid = None
            st.cache_data.clear()
            st.rerun()

    if st.session_state.show_report:
        generate_patient_report(df_full, models, get_fernet_cipher())
    elif st.session_state.show_details_for_pid:
        display_single_patient_full_details(df_full, models, get_fernet_cipher(), st.session_state.show_details_for_pid)
    elif selected_patients or st.session_state.patient_data or st.session_state.run_simulation:
        _render_live_feed_cards(df_full, models, get_fernet_cipher(), selected_patients, set_details_and_stop_simulation)
    else:
        st.header("Welcome to the Smart Ambulance Dashboard 👋")
        st.markdown("This clinical decision support system provides real-time monitoring and AI-driven insights for ambulance operations.")
        st.info("💡 **Get Started:** Select patients from the sidebar and click 'Start / Restart Live Feed' to view their real-time vitals and AI suggestions.")
        st.markdown("---")


if __name__ == "__main__":
    if 'logged_in' not in st.session_state: st.session_state.logged_in = False
    if 'show_reset_password_form' not in st.session_state: st.session_state.show_reset_password_form = False
    if 'user_type' not in st.session_state: st.session_state.user_type = None
    if 'user_type_for_reset' not in st.session_state: st.session_state.user_type_for_reset = None
    if 'patient_data' not in st.session_state: st.session_state.patient_data = []
    if 'run_simulation' not in st.session_state: st.session_state.run_simulation = False
    if 'time_step' not in st.session_state: st.session_state.time_step = 0
    if 'show_report' not in st.session_state: st.session_state.show_report = False
    if 'show_details_for_pid' not in st.session_state: st.session_state.show_details_for_pid = None

    load_css()

    if not st.session_state.user_type and not st.session_state.logged_in and not st.session_state.show_reset_password_form:
        st.title("Welcome to Smart Ambulance Dashboard")
        st.markdown("<h3>Select Your Role</h3>", unsafe_allow_html=True)

        col_left, col_center, col_right = st.columns([1, 2, 1])
        with col_center:
            if st.button("I am a Doctor", use_container_width=True, key="select_doctor_role"):
                st.session_state.user_type = "doctor"
                st.rerun()
            st.markdown("---")
            if st.button("I am Ambulance Staff", use_container_width=True, key="select_ambulance_role"):
                st.session_state.user_type = "ambulance"
                st.rerun()
        st.markdown("---")

    elif st.session_state.show_reset_password_form:
        reset_password_page()
    elif not st.session_state.logged_in:
        if st.session_state.user_type == "doctor":
            doctor_login_page()
        elif st.session_state.user_type == "ambulance":
            ambulance_ui.ambulance_login_page()
        else:
            if 'user_type' in st.session_state: del st.session_state['user_type']
            st.rerun()
    else:
        if st.session_state.user_type == "doctor":
            main_dashboard()
        elif st.session_state.user_type == "ambulance":
            ambulance_ui.ambulance_dashboard()
        else:
            for key in list(st.session_state.keys()):
                 if key not in ['theme.base']: del st.session_state[key]
            st.rerun()
