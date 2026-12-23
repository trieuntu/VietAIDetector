"""VietAIDetector — Main Entry Point"""

import os

from frontend.gradio_app import create_app

if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        # Gradio 4.44.1 rejects hostnames returned by its IP-only discovery step.
        share_server_address=os.getenv("GRADIO_SHARE_SERVER_ADDRESS") or "gradio-live.com:7000",
        share_server_protocol="https",
        show_api=False,
        debug=True,
    )
