document.addEventListener('DOMContentLoaded', () => {
    const registerBtn = document.getElementById('register-btn');
    const nameInput = document.getElementById('employee-name');
    const statusBox = document.getElementById('status-box');
    const statusText = document.getElementById('status-text');
    
    let isRegistering = false;

    function showStatus(msg, type) {
        if (!statusBox) return;
        statusBox.style.display = "flex";
        statusBox.className = "status-indicator " + type;
        statusText.innerText = msg;
        
        if (type === 'success' || type === 'error') {
            setTimeout(() => {
                statusBox.style.display = "none";
            }, 5000);
        }
    }

    // Registration Handler
    if (registerBtn) {
        registerBtn.addEventListener('click', async () => {
            const name = nameInput.value.trim();
            if (!name) {
                showStatus("Please enter a name first.", "error");
                return;
            }
            
            isRegistering = true;
            registerBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';
            registerBtn.disabled = true;
            
            showStatus("Capturing image from live feed...", "info");
            
            try {
                // We send only the name - the backend will read the current cv2 frame automatically!
                const response = await fetch('/register', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: name })
                });
                
                const result = await response.json();
                
                if (result.success) {
                    showStatus(result.message, "success");
                    nameInput.value = "";
                } else {
                    showStatus(result.message, "error");
                }
            } catch (error) {
                console.error(error);
                showStatus("An error occurred during registration.", "error");
            } finally {
                isRegistering = false;
                registerBtn.innerHTML = '<i class="fa-solid fa-user-plus" style="margin-right: 0.5rem;"></i> Capture & Register';
                registerBtn.disabled = false;
            }
        });
    }
});
