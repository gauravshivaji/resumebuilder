import streamlit as st
from huggingface_hub import InferenceClient
import time

# --- Page Setup ---
st.set_page_config(page_title="GenAI Resume Builder", page_icon="🤖", layout="wide")

# --- Model Configuration ---
MODEL_ID = "meta-llama/Meta-Llama-3-70B-Instruct"

# --- Read API token from Streamlit Secrets ---
try:
    API_TOKEN = st.secrets["HF_TOKEN"]
except KeyError:
    st.error("Hugging Face API token not found in Streamlit secrets.", icon="🚨")
    st.info("Please add `HF_TOKEN = 'your_hf_api_key_here'` to your .streamlit/secrets.toml file and restart the app.")
    st.stop()

# --- Helper Function for API Call ---
def call_llama_api(api_token, company_name, job_description):
    """
    Calls the Llama 3 70B model using InferenceClient.
    """
    try:
        # Initialize the Inference Client
        client = InferenceClient(model=MODEL_ID, token=api_token)
        
        # Construct the detailed prompt for Llama 3
        # We use the [INST]...[/INST] format
        prompt = f"""
[INST]
You are an expert career coach and professional resume writer. Your task is to generate a complete, tailored resume from scratch for a fictional (but realistic) candidate applying for a job at a specific company.

HERE IS THE INPUT:
-   **Company Name:** {company_name}
-   **Job Description:** {job_description}

YOUR TASK (MUST FOLLOW ALL STEPS):
1.  **Analyze the Role:** First, analyze the **Job Description** to identify the key technical skills, soft skills, and experiences required.
2.  **Use Internal Knowledge:** Second, use your vast internal knowledge about the **Company Name** ({company_name}) to understand its industry, products, and general technology stack.
3.  **Create a Candidate Profile:** Invent a realistic candidate who would be a perfect fit for this role and company.
4.  **Generate the Resume:** Write a complete, one-page resume for this fictional candidate in professional Markdown format.

THE RESUME MUST INCLUDE:
-   **Full Name** (Invent one)
-   **Contact Info** (e.g., `(123) 456-7890 | email@example.com | linkedin.com/in/fictional-candidate`)
-   **Professional Summary:** A 3-4 sentence summary that directly targets the job description and mentions the company.
-   **Technical Skills:** A list of programming languages, frameworks, and tools relevant to the job.
-   **Soft Skills:** A list of relevant non-technical skills.
-   **Professional Experience:** 1-2 fictional (but relevant) past jobs. Rewrite the bullet points to use strong action verbs and embed keywords from the job description. Show impact (e.g., "Increased X by Y%").
-   **Projects:** 1-2 fictional (but realistic) projects that showcase the skills needed for the job.
-   **Education:** A fictional degree (e.g., "B.Tech in Computer Science").

Ensure the entire output is in clean, professional Markdown. Do not include any text before or after the resume itself.
[/INST]
"""  # <-- THIS WAS THE FIX! Added the closing triple quotes.

        
        # Use a list of messages for chat_completion, as in your example
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        # Call the API using .chat_completion()
        response = client.chat_completion(
            messages=messages,
            max_tokens=1500, # Give it enough space to write a full resume
            stream=False,
        )
        
        # Extract and return the text
        return response.choices[0].message.content

    except Exception as e:
        st.error(f"An error occurred while calling the Hugging Face API: {e}", icon="🚨")
        if "authorization" in str(e).lower():
            st.error("This may be due to an invalid API token. Please check your token.")
        elif "503" in str(e) or "loading" in str(e).LOWER():
            st.error(f"The model '{MODEL_ID}' is currently loading on Hugging Face. Please try again in a few minutes.")
        return None

# --- Streamlit App UI ---
st.title(f"GenAI Resume Builder 🤖📄✨")
st.markdown(f"Generates a complete resume from scratch using **{MODEL_ID}**.")
st.markdown("---")

# Get Hugging Face API Token
# We no longer need the text input, as the key is read from secrets.
st.info("Using Hugging Face API Token from Streamlit Secrets.", icon="✅")

st.markdown("---")
st.subheader("1. Enter Job Details")

# Use columns for a cleaner layout
col1, col2 = st.columns([1, 2])

with col1:
    company_name = st.text_input("Company Name", placeholder="e.g., Google, Microsoft, etc.")

with col2:
    job_description = st.text_area("Target Job Description", height=200, placeholder="Paste the entire job description here...")

st.markdown("---")

# Generate Button
if st.button("Generate Complete Resume", type="primary", use_container_width=True):
    # 1. Validate inputs
    # We no longer need to check for the api_key variable
    if not all([company_name, job_description]):
        st.warning("Please enter both the Company Name and Job Description.")
    else:
        spinner_message = f"AI is generating your resume using {MODEL_ID}... This may take a moment."
        if "70B" in MODEL_ID:
            spinner_message += " (This is a large model, so it can be slow if it's loading!)"
            
        with st.spinner(spinner_message):
            
            # 2. Call the API
            start_time = time.time()
            # Use the API_TOKEN variable loaded from secrets
            generated_resume = call_llama_api(API_TOKEN, company_name, job_description)
            end_time = time.time()
            
            if generated_resume:
                st.subheader("Your AI-Generated Resume")
                st.markdown(generated_resume)
                st.success(f"Resume generated in {end_time - start_time:.2f} seconds.")
                
                # Add a copy-to-clipboard button
                st.code(generated_resume, language="markdown")
                st.info("The box above is for easy copying. Your formatted resume is displayed above it.")
            else:
                # Errors are handled inside the API call function
                pass

