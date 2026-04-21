# IMPORTOK

import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.signal import butter, lfilter

import mne
from moabb.datasets import BNCI2014_001
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from huggingface_hub import login

import warnings
import logging

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# UI SETUP
st.set_page_config(layout="wide")
st.title("🧠 EEG Real-Time Stream")

chart = st.line_chart()
pred_placeholder = st.empty()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ADAT BETÖLTÉS
@st.cache_resource
def load_data():
    dataset = BNCI2014_001()
    subject_list = [1, 2]
    data = dataset.get_data(subjects=subject_list)

    raw_list = []
    for subj in subject_list:
        for session_name, runs in data[subj].items():
            for run_name, raw_run in runs.items():
                raw_list.append(raw_run)

    raw = mne.concatenate_raws(raw_list)
    raw.filter(7., 35., verbose=False)

    events_found, event_id_found = mne.events_from_annotations(raw, verbose=False)

    final_mapping = {}
    for name in event_id_found.keys():
        lower = name.lower()
        if 'left' in lower: final_mapping[name] = 769
        elif 'right' in lower: final_mapping[name] = 770
        elif 'feet' in lower: final_mapping[name] = 771
        elif 'tongue' in lower: final_mapping[name] = 772

    events, _ = mne.events_from_annotations(raw, event_id=final_mapping, verbose=False)

    event_id_target = {'Bal Kéz':769,'Jobb Kéz':770,'Láb':771,'Nyelv':772}

    epochs = mne.Epochs(raw, events, event_id_target,
                        tmin=0.5, tmax=3.5,
                        baseline=None,
                        preload=True,
                        verbose=False)

    epochs.pick("eeg")

    X = epochs.get_data()
    labels = epochs.events[:, -1]

    label_map = {769:0,770:1,771:2,772:3}
    y = np.array([label_map[l] for l in labels])

    return X, y

X, y = load_data()

# NORMALIZÁLÁS
scaler = StandardScaler()
X = scaler.fit_transform(X.reshape(len(X), -1)).reshape(X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

# DATASET
class EEGWindowDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, win=128, step=64):
        self.X = X
        self.y = y
        self.win = win
        self.step = step
        self.index_map = []

        for i in range(len(X)):
            T = X.shape[2]
            for s in range(0, T-win, step):
                self.index_map.append((i,s))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        i,s = self.index_map[idx]
        x = self.X[i,:,s:s+self.win]
        y = self.y[i]
        return torch.from_numpy(x).float(), torch.tensor(y)

train_loader = DataLoader(
    EEGWindowDataset(X_train,y_train),
    batch_size=32,
    shuffle=True
)

# MODEL
class CNN1DNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(22,32,25,padding=12)
        self.conv2 = nn.Conv1d(32,64,15,padding=7)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64,4)

    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

@st.cache_resource
def train_model():
    model = CNN1DNet().to(device)
    opt = optim.Adam(model.parameters(),lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(2):
        for xb,yb in train_loader:
            xb,yb = xb.to(device), yb.to(device)

            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out,yb)
            loss.backward()
            opt.step()

    return model

if "cnn_model" not in st.session_state:
    st.session_state.cnn_model = train_model()

model = st.session_state.cnn_model
model.eval()

# LLM BETÖLTÉS
@st.cache_resource
def load_llm():
    login(token="token")

    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=None
    ).to(device)
    text_gen = pipeline(
        "text-generation", model=llm_model, tokenizer=tokenizer,
        model_kwargs={"dtype": torch.float16}
    )
    return tokenizer, text_gen

if "llm" not in st.session_state:
    st.session_state.tokenizer, st.session_state.text_generator = load_llm()

tokenizer = st.session_state.tokenizer
text_generator = st.session_state.text_generator

# LLM FÜGGVÉNYEK
def generate_report(window, fs=250):
    def butter_bandpass(low, high, fs, order=4):
        nyq = 0.5 * fs
        b, a = butter(order, [low/nyq, high/nyq], btype='band')
        return b, a

    b, a = butter_bandpass(8, 30, fs)
    filtered = lfilter(b, a, window, axis=1)

    left   = filtered[6:9]
    center = filtered[[3, 9, 15]]
    right  = filtered[10:13]

    def power(x): return np.log(np.var(x) + 1e-6)

    return f"""
Bal: {power(left):.2f}
Közép: {power(center):.2f}
Jobb: {power(right):.2f}
"""

def llm_predict(report):
    messages = [
        {"role": "system", "content": """
Te egy klinikai neurofiziológus vagy. Szűrt (8-30Hz) EEG adatokat elemzel.

DIAGNÓZIS SZABÁLYOK (ERD = Legalacsonyabb Energia):
1. JOBB KÉZ: Határozott energiaminimum a BAL oldalon.
2. BAL KÉZ: Határozott energiaminimum a JOBB oldalon.
3. LÁB: Energiaminimum a KÖZÉPSŐ (Cz) csatornákon.
4. NYELV: "Kizárásos diagnózis". Ha az energiaértékek nagyon közel vannak egymáshoz (nincs fókusz), vagy ugrálnak, akkor ez a Nyelv.
"""},
        {"role": "user", "content": report}
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    out = text_generator(
        prompt,
        max_new_tokens=50,
        temperature=0.2,
        do_sample=True
    )

    text = out[0]["generated_text"][len(prompt):].lower()

    if "jobb kéz" in text: return 1
    if "bal kéz" in text: return 0
    if "láb" in text: return 2
    return 3

# STREAM LOGIKA
def stream_signal(signal, chunk=32):
    for i in range(0, signal.shape[1], chunk):
        yield signal[:, i:i+chunk]

def buffer_windows(stream, win=128, step=64):
    buf = np.zeros((22,0))
    for chunk in stream:
        buf = np.concatenate([buf,chunk],axis=1)
        while buf.shape[1] >= win:
            yield buf[:,:win]
            buf = buf[:,step:]

label_names = ["Bal Kéz","Jobb Kéz","Láb","Nyelv"]

# STREAM FUTTATÁS (UI)
if "running" not in st.session_state:
    st.session_state.running = False

col1, col2 = st.columns(2)

with col1:
    if st.button("Start Predictions"):
        st.session_state.running = True

with col2:
    if st.button("Stop"):
        st.session_state.running = False


if st.session_state.running:

    chart_data = []
    max_points = 200
    last_llm = 0

    sample = X_test[0]
    true_label = label_names[y_test[0]]

    st.write(f"True Label: **{true_label}**")

    stream  = stream_signal(sample)
    windows = buffer_windows(stream)

    for counter, w in enumerate(windows, start=1):

        if not st.session_state.running:
            break

        t0 = time.time()

        # CNN 
        inp = torch.from_numpy(w).float().unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(inp)
            cnn_idx = torch.argmax(out, 1).item()

        cnn_name = label_names[cnn_idx]

        # LLM 
        if counter % 5 == 0:
            report = generate_report(w)
            last_llm = llm_predict(report)

        llm_name = label_names[last_llm]

        chart_data.extend(w[0].tolist())
        chart_data = chart_data[-max_points:]

        chart.line_chart(chart_data)

        # UI
        pred_placeholder.markdown(
            f"### CNN: **{cnn_name}** | LLM: **{llm_name}**"
        )

        elapsed = time.time() - t0
        time.sleep(max(0.05, 0.2 - elapsed))

    st.session_state.running = False

    st.rerun()