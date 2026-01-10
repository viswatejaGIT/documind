import streamlit as st
import google.generativeai as genai

try:
    # 1. Setup
    api_key = st.secrets["GEMINI_API_KEY"]
    genai.configure(api_key=api_key)

    print(f"✅ API Key loaded: {api_key[:5]}... (verified format)")
    
    # 2. Fetch Models
    print("\n🔍 Querying Google API for available models...")
    models = list(genai.list_models())
    
    found_any = False
    for m in models:
        if 'generateContent' in m.supported_generation_methods:
            print(f"   - {m.name}")
            found_any = True
            
    if not found_any:
        print("\n❌ No text generation models found. Check if the 'Generative AI API' is enabled in your Google Console.")
    else:
        print("\n✅ SUCCESS: Use one of the names above exactly as listed (e.g., 'gemini-1.5-flash').")

except Exception as e:
    print(f"\n❌ CRITICAL ERROR: {str(e)}")
    print("This suggests your 'google-generativeai' package might be too old or the Key is invalid.")