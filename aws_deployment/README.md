# LegalOS on AWS EC2

`deployRun.py` serves the agentic chatbot (`config/agentic_v1.json`) on port 5000: a one-page chat interface at `/` and a JSON endpoint at `POST /chat`. It builds the same graph as `python -m chatbot.main --config config/agentic_v1.json` and answers one question at a time. Everything runs on the instance; no API keys are needed.

## What the instance needs

| Item | Value |
|---|---|
| OS | Ubuntu 22.04 with Python 3.11 (the code needs 3.11; 22.04 ships 3.10) |
| Size | At least 8 GB RAM (`m7i-flex.large`: 2 vCPU, 8 GB) plus a 4 GB swap file |
| Disk | 30 GB |
| Ports | 22 (SSH, your IP only) and 5000 (chat page) |
| Models | `qwen2.5:3b-instruct` and `qwen3:4b-instruct-2507-q4_K_M` in Ollama (about 4.4 GB) |
| Data | `vectorDB/` (about 330 MB, not in git); the Act files come with the repository |

On a 2-vCPU instance an answer takes several minutes; the page says so.

## 1. Prepare the instance

Run on the instance:

```bash
# Swap: two small models plus Python are tight in 8 GB.
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

sudo apt-get update -y && sudo apt-get install -y git
# Python 3.11 from the deadsnakes PPA.
sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt-get install -y python3.11 python3.11-venv

# Ollama, keeping one model in memory at a time.
curl -fsSL https://ollama.com/install.sh | sh
sudo mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_MAX_LOADED_MODELS=1"\n' | sudo tee /etc/systemd/system/ollama.service.d/override.conf
sudo systemctl daemon-reload && sudo systemctl restart ollama
ollama pull qwen2.5:3b-instruct
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

## 2. Get the code and data

On the instance, clone the branch to deploy:

```bash
git clone --branch <branch> https://github.com/prasenjitb-cloud/legalos.git ~/legalos
python3.11 -m venv ~/venv
~/venv/bin/pip install -r ~/legalos/aws_deployment/requirements.txt
# Download the embedding model once so the server can start offline.
~/venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en')"
```

From your machine, in the repository root, copy the vector database:

```bash
scp -i <key.pem> -r vectorDB ubuntu@<EC2_IP>:~/legalos/
```

## 3. Run the server

Create `/etc/systemd/system/legalos.service` so the server starts on boot:

```ini
[Unit]
Description=LegalOS chatbot
After=network-online.target ollama.service

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/legalos
Environment=HF_HUB_OFFLINE=1
ExecStart=/home/ubuntu/venv/bin/python -m aws_deployment.deployRun --config config/agentic_v1.json
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now legalos
journalctl -u legalos -f    # wait for "Running on http://0.0.0.0:5000"
```

Open `http://<EC2_IP>:5000/` and ask a question, or call the API:

```bash
curl -X POST http://<EC2_IP>:5000/chat -H "Content-Type: application/json" \
  -d '{"message": "My husband left me 3 years ago and has not come back. Can I get a divorce?"}'
```

The reply is the same text the terminal chatbot prints: an answer followed by "Relevant law".

## 4. Update to a newer commit

```bash
cd ~/legalos && git pull && sudo systemctl restart legalos
```

## Keeping cost down

Stop the instance when it is not in use (`aws ec2 stop-instances --instance-ids <id>`); a stopped instance only pays for its disk and Elastic IP. A cron job can stop it automatically, for example after three hours without a `POST /chat` line in `journalctl -u legalos`.
