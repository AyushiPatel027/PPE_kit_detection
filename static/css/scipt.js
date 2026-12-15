document.addEventListener("DOMContentLoaded", function () {
    const imageContainer = document.getElementById("image-container");
    const image = document.getElementById("image");
    const message = document.getElementById("message");

    // Function to display an image for 5 seconds
    function displayImage(imageBlob, messageText) {
        // Display the image and message
        image.src = URL.createObjectURL(imageBlob);
        message.textContent = messageText;

        // Show the image for 5 seconds
        imageContainer.style.display = "block";
        setTimeout(function () {
            imageContainer.style.display = "none";
        }, 5000);
    }

    // Handle the incoming POST request
    async function handlePostRequest() {
        try {
            const response = await fetch("/upload", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    message: "Your message here",
                    imageBlob: "Your image blob here" // Replace with your blob data
                })
            });

            if (response.ok) {
                const data = await response.json();
                displayImage(data.imageBlob, data.message);
            } else {
                console.error("Error in POST request");
            }
        } catch (error) {
            console.error("Error:", error);
        }
    }

    // Call the function to handle the POST request
    handlePostRequest();
});
