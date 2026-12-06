import streamlit as st
import requests
from PIL import Image

st.title('image')
file = st.file_uploader('image', type=['png', 'jpg', 'jpeg'])

if st.button('pred') and file:
    img = Image.open(file)
    st.image(img)

    files = requests.post(
        'http://127.0.0.1:8001/predict',
        files = {'file': (file.name, file.getvalue(), file.type)}
    )
    if files.status_code == 200:
        res = files.json()
        st.success(res["A"])
    else:
        st.error(files.text)