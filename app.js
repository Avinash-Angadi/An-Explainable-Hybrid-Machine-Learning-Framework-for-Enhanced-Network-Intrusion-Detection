// ============================================================
// ADVANCED HYBRID IDS - FRONTEND
// ============================================================

const form = document.getElementById("predictForm");
const btnPredict = document.getElementById("btnPredict");
const statusSummary = document.getElementById("statusSummary");
const resultsContainer = document.getElementById("resultsContainer");
const loader = document.getElementById("loadingOverlay");

let attackTypesChartInstance = null;

// Prevent form submission
form.addEventListener("submit", (e) => e.preventDefault());

// Main prediction handler
btnPredict.addEventListener("click", async () => {
  const file = document.getElementById("file").files[0];
  
  if (!file) {
    showAlert("⚠️ Please select a CSV file first.", "warning");
    return;
  }

  const threshold = parseFloat(document.getElementById("threshold").value) / 100;

  const fd = new FormData();
  fd.append("file", file);
  fd.append("threshold", threshold);

  // Show loader
  loader.classList.remove("hidden");
  statusSummary.innerHTML = "";
  resultsContainer.classList.add("hidden");

  try {
    const res = await fetch("/api/predict", { 
      method: "POST", 
      body: fd 
    });
    
    const data = await res.json();
    loader.classList.add("hidden");

    if (!res.ok) {
      throw new Error(data.error || "Analysis failed!");
    }

    // Display results
    displayResults(data.result);
    resultsContainer.classList.remove("hidden");

    // Smooth scroll to results
    setTimeout(() => {
      resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);

  } catch (err) {
    loader.classList.add("hidden");
    showAlert(`❌ ${err.message}`, "error");
  }
});


// ============================================================
// DISPLAY RESULTS
// ============================================================
function displayResults(result) {
  const isSafe = result.status.includes("Safe");
  const attackPct = (result.attack_ratio * 100).toFixed(2);

  // Status Summary Card
  statusSummary.innerHTML = `
    <div class="flex flex-col md:flex-row items-center justify-center gap-6 animate-fade-in">
      <div class="flex flex-col items-center">
        <div class="text-8xl mb-3 animate-pulse-slow">${isSafe ? '🟢' : '🔴'}</div>
        <div class="text-3xl font-bold ${isSafe ? 'text-green-400' : 'text-red-400'} mb-2">
          ${isSafe ? 'System Safe' : 'Under Attack'}
        </div>
        <div class="text-gray-400 text-sm">
          ${attackPct}% of traffic flagged as malicious
        </div>
      </div>
      
      <div class="grid grid-cols-2 gap-4">
        <div class="bg-gradient-to-br from-cyan-900/30 to-blue-900/30 border border-cyan-500/40 rounded-lg p-4 text-center transform hover:scale-105 transition-transform">
          <div class="text-3xl font-bold text-cyan-300">${result.total_packets.toLocaleString()}</div>
          <div class="text-sm text-gray-400 mt-1">Total Packets</div>
        </div>
        <div class="bg-gradient-to-br from-red-900/30 to-orange-900/30 border border-red-500/40 rounded-lg p-4 text-center transform hover:scale-105 transition-transform">
          <div class="text-3xl font-bold text-red-300">${result.malicious_packets.toLocaleString()}</div>
          <div class="text-sm text-gray-400 mt-1">Malicious</div>
        </div>
      </div>
    </div>
  `;

  // Attack Overview Cards
  const avgConf = (result.avg_confidence * 100).toFixed(1);
  const confColor = result.avg_confidence > 0.8 ? 'text-green-400' : 
                    result.avg_confidence > 0.6 ? 'text-yellow-400' : 'text-red-400';

  document.getElementById("attackOverview").innerHTML = `
    <div class="bg-gradient-to-br from-cyan-900/20 to-blue-900/20 border border-cyan-500/30 rounded-lg p-4 hover:border-cyan-500/60 transition-all">
      <div class="text-sm text-gray-400 mb-1">Attack Ratio</div>
      <div class="text-2xl font-bold text-cyan-300">${attackPct}%</div>
      <div class="text-xs text-gray-500 mt-1">${result.malicious_packets} / ${result.total_packets}</div>
    </div>
    
    <div class="bg-gradient-to-br from-purple-900/20 to-pink-900/20 border border-purple-500/30 rounded-lg p-4 hover:border-purple-500/60 transition-all">
      <div class="text-sm text-gray-400 mb-1">Avg Confidence</div>
      <div class="text-2xl font-bold ${confColor}">${avgConf}%</div>
      <div class="text-xs text-gray-500 mt-1">Model certainty</div>
    </div>
    
    <div class="bg-gradient-to-br from-orange-900/20 to-red-900/20 border border-orange-500/30 rounded-lg p-4 hover:border-orange-500/60 transition-all">
      <div class="text-sm text-gray-400 mb-1">Low Confidence</div>
      <div class="text-2xl font-bold text-orange-300">${result.low_confidence_count}</div>
      <div class="text-xs text-gray-500 mt-1">Need review</div>
    </div>
    
    <div class="bg-gradient-to-br from-green-900/20 to-emerald-900/20 border border-green-500/30 rounded-lg p-4 hover:border-green-500/60 transition-all">
      <div class="text-sm text-gray-400 mb-1">Model Type</div>
      <div class="text-lg font-bold text-green-300">4-Model</div>
      <div class="text-xs text-gray-500 mt-1">Ensemble</div>
    </div>
  `;

  // Attack Types Distribution
  if (result.attack_types && Object.keys(result.attack_types).length > 0) {
    document.getElementById("attackTypesSection").classList.remove("hidden");
    
    const types = Object.keys(result.attack_types);
    const counts = Object.values(result.attack_types);
    
    // Destroy previous chart
    if (attackTypesChartInstance) {
      attackTypesChartInstance.destroy();
    }
    
    // Create new chart
    const ctx = document.getElementById("attackTypesChart");
    attackTypesChartInstance = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: types,
        datasets: [{
          data: counts,
          backgroundColor: [
            'rgba(239, 68, 68, 0.8)',
            'rgba(251, 146, 60, 0.8)',
            'rgba(234, 179, 8, 0.8)',
            'rgba(132, 204, 22, 0.8)',
            'rgba(14, 165, 233, 0.8)',
            'rgba(168, 85, 247, 0.8)',
            'rgba(236, 72, 153, 0.8)',
            'rgba(249, 115, 22, 0.8)'
          ],
          borderColor: 'rgba(0, 255, 255, 0.3)',
          borderWidth: 2
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
          legend: {
            position: 'right',
            labels: { 
              color: '#e5e7eb', 
              font: { size: 12 },
              padding: 15
            }
          },
          title: {
            display: true,
            text: 'Attack Type Distribution',
            color: '#67e8f9',
            font: { size: 16, weight: 'bold' }
          }
        }
      }
    });
    
    // Attack types list
    let listHTML = '<div class="space-y-2">';
    const total = counts.reduce((a, b) => a + b, 0);
    
    types.forEach((type, i) => {
      const pct = ((counts[i] / total) * 100).toFixed(1);
      const color = i % 3 === 0 ? 'red' : i % 3 === 1 ? 'orange' : 'yellow';
      
      listHTML += `
        <div class="bg-${color}-900/20 border border-${color}-500/30 rounded-lg p-3 flex justify-between items-center hover:border-${color}-500/60 transition-all">
          <div class="flex items-center">
            <span class="w-3 h-3 rounded-full bg-${color}-500 mr-3"></span>
            <span class="font-semibold text-${color}-300">${type}</span>
          </div>
          <div class="text-right">
            <div class="text-xl font-bold text-white">${counts[i].toLocaleString()}</div>
            <div class="text-xs text-gray-400">${pct}%</div>
          </div>
        </div>
      `;
    });
    listHTML += '</div>';
    
    document.getElementById("attackTypesList").innerHTML = listHTML;
  }

  // SHAP Visualization
  const timestamp = new Date().getTime();
  const shapImg = document.getElementById("shapSummary");
  shapImg.src = `/models/${result.shap_summary}?t=${timestamp}`;
  shapImg.onerror = function() {
    this.parentElement.innerHTML = '<p class="text-gray-500 text-center p-4">SHAP visualization not available</p>';
  };

  // Suspicious Packets Table
  if (result.suspicious_rows && result.suspicious_rows.length > 0) {
    document.getElementById("suspiciousSection").classList.remove("hidden");
    document.getElementById("suspiciousCount").textContent = 
      `Showing top ${result.suspicious_rows.length} packets`;
    
    let tableHTML = `
      <div class="overflow-x-auto">
        <table class="w-full text-sm border-collapse">
          <thead class="text-cyan-400 border-b-2 border-cyan-700 bg-gray-900/50 sticky top-0">
            <tr>
              <th class="px-3 py-3 text-left">#</th>
              <th class="px-3 py-3 text-left">Attack Score</th>
              <th class="px-3 py-3 text-left">Type</th>
              <th class="px-3 py-3 text-left">Confidence</th>
              <th class="px-3 py-3 text-left">Top Anomalies</th>
              <th class="px-3 py-3 text-left">Actions</th>
            </tr>
          </thead>
          <tbody>
    `;

    result.suspicious_rows.slice(0, 50).forEach((row, i) => {
      const score = row.hybrid_score.toFixed(4);
      const conf = (row.confidence * 100).toFixed(1);
      const riskClass = score > 0.8 ? 'text-red-400' : 
                        score > 0.6 ? 'text-orange-400' : 'text-yellow-400';
      
      let anomaliesHTML = '';
      if (row.anomalies && row.anomalies.length > 0) {
        row.anomalies.slice(0, 3).forEach(a => {
          const impactColor = a.impact > 0 ? 
            'bg-red-900/40 text-red-300 border-red-500/50' : 
            'bg-blue-900/40 text-blue-300 border-blue-500/50';
          
          anomaliesHTML += `
            <span class="inline-block ${impactColor} px-2 py-1 rounded text-xs mr-1 mb-1 border font-mono">
              ${truncateString(a.feature, 15)}: ${a.value.toFixed(2)}
            </span>
          `;
        });
      } else {
        anomaliesHTML = '<span class="text-gray-500 text-xs italic">No data</span>';
      }

      const rowData = JSON.stringify(row).replace(/"/g, '&quot;');

      tableHTML += `
        <tr class="border-b border-gray-700/40 hover:bg-cyan-900/10 transition-colors">
          <td class="px-3 py-3 font-semibold text-gray-300">${i + 1}</td>
          <td class="px-3 py-3 font-mono ${riskClass} font-bold">${score}</td>
          <td class="px-3 py-3 text-purple-300 font-semibold">${row.predicted_class || 'Unknown'}</td>
          <td class="px-3 py-3">
            <div class="flex items-center">
              <div class="w-16 bg-gray-700 rounded-full h-2 mr-2">
                <div class="bg-cyan-500 h-2 rounded-full" style="width: ${conf}%"></div>
              </div>
              <span class="text-xs">${conf}%</span>
            </div>
          </td>
          <td class="px-3 py-3 max-w-md">${anomaliesHTML}</td>
          <td class="px-3 py-3">
            <button onclick='showPacket(${rowData})' 
              class="px-3 py-1.5 bg-gradient-to-r from-cyan-700/50 to-blue-700/50 hover:from-cyan-600 hover:to-blue-600 rounded-md text-cyan-200 text-xs font-semibold border border-cyan-500/30 transition-all transform hover:scale-105">
              🔍 View
            </button>
          </td>
        </tr>
      `;
    });

    tableHTML += `
          </tbody>
        </table>
      </div>
    `;
    
    document.getElementById("suspiciousTable").innerHTML = tableHTML;
  }
}


// ============================================================
// PACKET DETAIL MODAL
// ============================================================
function showPacket(row) {
  // Prediction info
  const predHTML = `
    <div class="grid grid-cols-2 gap-4 text-sm">
      <div class="bg-purple-900/20 p-3 rounded border border-purple-500/30">
        <div class="text-gray-400 text-xs mb-1">Predicted Class</div>
        <div class="font-semibold text-purple-300 text-lg">${row.predicted_class || 'N/A'}</div>
      </div>
      <div class="bg-red-900/20 p-3 rounded border border-red-500/30">
        <div class="text-gray-400 text-xs mb-1">Attack Score</div>
        <div class="font-mono font-bold text-red-300 text-lg">${row.hybrid_score.toFixed(4)}</div>
      </div>
      <div class="bg-green-900/20 p-3 rounded border border-green-500/30">
        <div class="text-gray-400 text-xs mb-1">Confidence</div>
        <div class="font-semibold text-green-300 text-lg">${(row.confidence * 100).toFixed(2)}%</div>
      </div>
      <div class="bg-cyan-900/20 p-3 rounded border border-cyan-500/30">
        <div class="text-gray-400 text-xs mb-1">Risk Level</div>
        <div class="font-bold text-cyan-300 text-lg">
          ${row.hybrid_score > 0.8 ? '🔴 CRITICAL' : 
            row.hybrid_score > 0.6 ? '🟠 HIGH' : '🟡 MEDIUM'}
        </div>
      </div>
    </div>
  `;
  document.getElementById("packetPrediction").innerHTML = predHTML;

  // Anomalies
  if (row.anomalies && row.anomalies.length > 0) {
    let anomHTML = '<div class="space-y-2 max-h-60 overflow-y-auto">';
    
    row.anomalies.forEach((a, idx) => {
      const impactDir = a.impact > 0 ? '↑ Increases' : '↓ Decreases';
      const impactColor = a.impact > 0 ? 'text-red-400' : 'text-blue-400';
      const bgColor = a.impact > 0 ? 'bg-red-900/20' : 'bg-blue-900/20';
      const borderColor = a.impact > 0 ? 'border-red-500/30' : 'border-blue-500/30';
      
      anomHTML += `
        <div class="${bgColor} border ${borderColor} rounded p-3">
          <div class="flex items-center justify-between mb-2">
            <span class="font-semibold text-cyan-200">${idx + 1}. ${a.feature}</span>
            <span class="text-xs bg-black/40 px-2 py-1 rounded font-mono">
              ${a.value.toFixed(6)}
            </span>
          </div>
          <div class="text-sm ${impactColor} flex items-center">
            <span class="mr-2">${impactDir} attack probability</span>
            <span class="font-mono text-xs bg-black/40 px-2 py-0.5 rounded">
              ${a.impact > 0 ? '+' : ''}${a.impact.toFixed(4)}
            </span>
          </div>
        </div>
      `;
    });
    
    anomHTML += '</div>';
    document.getElementById("packetAnomalies").innerHTML = anomHTML;
  } else {
    document.getElementById("packetAnomalies").innerHTML = 
      '<p class="text-gray-500 italic">No anomaly data available for this packet</p>';
  }

  // Full data
  const filteredRow = { ...row };
  delete filteredRow.anomalies;
  document.getElementById("packetData").textContent = JSON.stringify(filteredRow, null, 2);

  document.getElementById("packetModal").classList.remove("hidden");
}

function closePacketModal() {
  document.getElementById("packetModal").classList.add("hidden");
}


// ============================================================
// UTILITY FUNCTIONS
// ============================================================
function showAlert(message, type = "info") {
  const colors = {
    error: "bg-red-900/30 border-red-500 text-red-300",
    warning: "bg-yellow-900/30 border-yellow-500 text-yellow-300",
    info: "bg-blue-900/30 border-blue-500 text-blue-300",
    success: "bg-green-900/30 border-green-500 text-green-300"
  };

  statusSummary.innerHTML = `
    <div class="${colors[type]} border-2 rounded-lg p-4 text-center animate-fade-in">
      <p class="font-semibold text-lg">${message}</p>
    </div>
  `;
}

function truncateString(str, maxLen) {
  return str.length > maxLen ? str.substring(0, maxLen) + '...' : str;
}


// ============================================================
// KEYBOARD SHORTCUTS
// ============================================================
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closePacketModal();
  }
});


// ============================================================
// PAGE LOAD
// ============================================================
window.addEventListener('load', () => {
  console.log('🛡️ Advanced Hybrid IDS Dashboard Loaded');
  console.log('📊 Ready for network traffic analysis');
});