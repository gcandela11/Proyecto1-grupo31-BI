// Variables globales para almacenar instancias de entrenamiento
let trainingInstances = [];

// Función para realizar predicciones
async function predict() {
    const text = document.getElementById('predictionText').value.trim();
    if (!text) {
        alert('Por favor, ingresa un texto para clasificar');
        return;
    }

    try {
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                textos: [text]
            })
        });

        const data = await response.json();
        
        // Mostrar resultados
        document.getElementById('results').classList.remove('hidden');
        document.getElementById('prediction').textContent = data.predictions[0];
        
        // Mostrar probabilidades
        const probsContainer = document.getElementById('probabilities');
        probsContainer.innerHTML = '';
        
        // Asumiendo que las probabilidades están en el mismo orden que las clases
        const classes = ['ODS1', 'ODS2', 'ODS3', 'ODS4', 'ODS5', 'ODS6', 'ODS7', 'ODS8', 
                        'ODS9', 'ODS10', 'ODS11', 'ODS12', 'ODS13', 'ODS14', 'ODS15', 
                        'ODS16', 'ODS17'];
        
        data.probabilities[0].forEach((prob, index) => {
            const probBar = createProbabilityBar(classes[index], prob);
            probsContainer.appendChild(probBar);
        });

    } catch (error) {
        console.error('Error:', error);
        alert('Error al realizar la predicción. Por favor, intenta de nuevo.');
    }
}

// Función para crear una barra de probabilidad
function createProbabilityBar(label, probability) {
    const percentage = (probability * 100).toFixed(2);
    
    const container = document.createElement('div');
    container.className = 'probability-bar';
    
    container.innerHTML = `
        <div class="probability-label">
            <span>${label}</span>
            <span>${percentage}%</span>
        </div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: ${percentage}%"></div>
        </div>
    `;
    
    return container;
}

// Función para agregar una instancia de entrenamiento
function addTrainingInstance() {
    const text = document.getElementById('trainingText').value.trim();
    const label = document.getElementById('trainingLabel').value.trim().toUpperCase();
    
    if (!text || !label) {
        alert('Por favor, completa tanto el texto como la etiqueta');
        return;
    }
    
    if (!label.match(/^ODS\d{1,2}$/)) {
        alert('La etiqueta debe estar en el formato ODS1, ODS2, ..., ODS17');
        return;
    }
    
    const instance = { text, label };
    trainingInstances.push(instance);
    
    // Actualizar lista visual
    updateInstancesList();
    
    // Limpiar campos
    document.getElementById('trainingText').value = '';
    document.getElementById('trainingLabel').value = '';
    
    // Habilitar botón de reentrenamiento
    document.getElementById('retrainButton').disabled = false;
}

// Función para actualizar la lista visual de instancias
function updateInstancesList() {
    const list = document.getElementById('instancesList');
    list.innerHTML = '';
    
    trainingInstances.forEach((instance, index) => {
        const li = document.createElement('li');
        li.innerHTML = `
            <span>${instance.label}: ${instance.text.substring(0, 50)}...</span>
            <span class="delete-instance" onclick="deleteInstance(${index})">❌</span>
        `;
        list.appendChild(li);
    });
}

// Función para eliminar una instancia
function deleteInstance(index) {
    trainingInstances.splice(index, 1);
    updateInstancesList();
    
    // Deshabilitar botón de reentrenamiento si no hay instancias
    if (trainingInstances.length === 0) {
        document.getElementById('retrainButton').disabled = true;
    }
}

// Función para reentrenar el modelo
async function retrain() {
    if (trainingInstances.length === 0) {
        alert('No hay instancias de entrenamiento');
        return;
    }

    try {
        const response = await fetch('http://localhost:8000/retrain', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                textos: trainingInstances.map(i => i.text),
                labels: trainingInstances.map(i => i.label)
            })
        });

        const data = await response.json();
        
        // Mostrar métricas
        document.getElementById('metrics').classList.remove('hidden');
        document.getElementById('metricsData').textContent = 
            JSON.stringify(data.metrics, null, 2);

        // Limpiar instancias después del reentrenamiento exitoso
        trainingInstances = [];
        updateInstancesList();
        document.getElementById('retrainButton').disabled = true;

        alert('Modelo reentrenado exitosamente');

    } catch (error) {
        console.error('Error:', error);
        alert('Error al reentrenar el modelo. Por favor, intenta de nuevo.');
    }
}