// ROLE CHECK
function checkRole() {
  let role = localStorage.getItem("role");
  if (role === "admin") window.location.href = "admin.html";
  if (!role) window.location.href = "index.html";
}

// LOGOUT
function logout() {
  localStorage.clear();
  window.location.href = "index.html";
}

// NAVIGATION
function goDashboard() { window.location.href = "dashboard.html"; }
function goPathway() { window.location.href = "pathway.html"; }
function goQuiz() { window.location.href = "quiz.html"; }


//dashboard
async function loadDashboard() {
  let token = localStorage.getItem("token");

  let res = await fetch(`${API_BASE}/dashboard`, {
    headers: { Authorization: `Bearer ${token}` }
  });

  let data = await res.json();

  document.getElementById("studentName").innerText = data.name;
  document.getElementById("progressText").innerText = data.progress + "%";
  document.getElementById("nextTopic").innerText = data.next_topic;
}


//pathway
async function loadPathway() {
  let token = localStorage.getItem("token");

  let res = await fetch(`${API_BASE}/ai-path`, {
    headers: { Authorization: `Bearer ${token}` }
  });

  let data = await res.json();

  let list = document.getElementById("pathList");
  list.innerHTML = "";

  data.topics.forEach(t => {
    let li = document.createElement("li");
    li.innerText = t;
    list.appendChild(li);
  });
}


//quiz
async function loadQuiz() {
  let token = localStorage.getItem("token");

  let res = await fetch(`${API_BASE}/quiz`, {
    headers: { Authorization: `Bearer ${token}` }
  });

  let data = await res.json();

  document.getElementById("questionText").innerText = data.question;

  let optionsDiv = document.getElementById("options");
  optionsDiv.innerHTML = "";

  data.options.forEach(opt => {
    optionsDiv.innerHTML += `
      <label><input type="radio" name="answer" value="${opt}"> ${opt}</label>
      <br>
    `;
  });
}

async function submitQuiz() {
  let answer = document.querySelector("input[name='answer']:checked").value;

  let res = await fetch(`${API_BASE}/submit-quiz`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({answer})
  });

  let data = await res.json();

  alert("Your score: " + data.score);
}


async function login() {
  const response = await fetch(`${API_BASE}/login`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      email: emailInput.value,
      password: passwordInput.value
    })
  });

  const data = await response.json();
  console.log(data);
}



new Chart(ctx, {
  type: "doughnut",
  data: {
    labels: ["Completed", "Pending"],
    datasets: [{
      data: [data.completed_topics, data.pending_topics]
    }]
  }
});



async function loadQuiz(topic) {
  const res = await fetch(`http://127.0.0.1:8000/quiz/${topic}`);
  const questions = await res.json();

  // display dynamically
}



async function getPath() {
  const res = await fetch("http://127.0.0.1:8000/ai/path", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      study_hours: 4,
      score: 70
    })
  });

  const data = await res.json();
  console.log("Your path:", data.recommended_path);
}



