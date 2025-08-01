from flask import Flask, request, jsonify
from flask_socketio import SocketIO, send
from main import PersonalizedLlama
import asyncio
from klymberragpipeline import build_index

user_profile = {
    "Name": "Alex (High School Student)",
    "Age": "16",
    # Big Five numeric values (not to be revealed to user):
    "BigFive_Openness": "3.2",
    "BigFive_Conscientiousness": "3.5",
    "BigFive_Extraversion": "2.8",
    "BigFive_Agreeableness": "3.7",
    "BigFive_Neuroticism": "3.9",
    # Additional context (use minimally in responses)
    "IkigaiFocus": "Enjoys coding and problem solving. Passionate about helping people.",
    "RecentProgress": "Completed a small group project on environmental art"
}

# 2. Initialize the personalized Llama
personalized_llama = PersonalizedLlama(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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",
    model_name="nvidia/llama-3.1-nemotron-70b-instruct",
    user_profile=user_profile
)


app = Flask(__name__)
app.config['SECRET_KEY'] = 'mysecret'

socketIo = SocketIO(app, cors_allowed_origins="*")

@app.route('/build_index', methods=['POST'])
def build_index_route():
    try:
        data = request.get_json()
        if not data or 'documents' not in data or 'faiss_file_path' not in data:
            return jsonify({'error': 'Missing required parameters: documents and faiss_file_path'}), 400
        
        documents = data['documents']
        faiss_file_path = data['faiss_file_path']
        
        asyncio.run(build_index(documents, faiss_file_path))
        return jsonify({
            'status': 'success',
            'message': 'Index built and saved successfully',
            'faiss_file_path': faiss_file_path
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/')
def index():
    return 'Socket.IO server is running.'

@socketIo.on('connect')
def on_connect():
    print('Client connected')

@socketIo.on('message')
def handleMessage(msg, faiss_file_path):
    print(f"Received message: {msg}")
    response = personalized_llama.respond(msg, faiss_file_path)
    send(f"response: {response}", broadcast=True)

@socketIo.on('disconnect')
def on_connect():
    print('Client connected')

    
if __name__ == "__main__":
    socketIo.run(app, host='0.0.0.0', port=5001)
