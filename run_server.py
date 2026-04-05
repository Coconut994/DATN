from pyngrok import ngrok

ngrok.set_auth_token("3BvehMbzIApABCyuXeT0fyW200n_2q3g4y1v9Ra7ofHc4HPEu")

public_url = ngrok.connect(5000)
print("="*50)
print("Server is running")
print("Public URL:", public_url)
print("="*50)

import subprocess
subprocess.run(["python", "app.py"])
