import base64

with open("diagram.mmd", "rb") as f:
    data = f.read()

encoded = base64.b64encode(data).decode("utf-8")
print(f"https://mermaid.ink/img/{encoded}")
