from openai import OpenAI
from klymberragpipeline import run_pipeline
from klymberragpipeline import build_index
import asyncio

class PersonalizedLlama:
    def __init__(self, base_url, api_key, model_name, user_profile):
        """
        Initialize the personalized Llama Model with user-specific data.

        :param base_url: The base URL for the API.
        :param api_key: API key for authentication.
        :param model_name: Name of the model to use.
        :param user_profile: Dictionary containing user-specific data (e.g., personality traits, preferences).
        """
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

        # We'll store the user profile, including Big Five info,
        # but we won't show numeric trait values in the final responses.
        self.user_profile = user_profile

    def generate_prompt(self, base_prompt, faiss_file_path):
        """
        Create a personalized prompt by embedding user-specific data, focusing on Big Five traits.

        :param base_prompt: The core instruction or task for the model.
        :return: A personalized prompt.
        """
        def trait_descriptor(trait_value):
            val = float(trait_value)
            if val >= 4.0:
                return "very high"
            elif val >= 3.0:
                return "moderately high"
            elif val >= 2.0:
                return "somewhat low"
            else:
                return "very low"

        # Convert numeric values to descriptors
        openness_desc = trait_descriptor(self.user_profile.get("BigFive_Openness", "3"))
        consc_desc = trait_descriptor(self.user_profile.get("BigFive_Conscientiousness", "3"))
        extra_desc = trait_descriptor(self.user_profile.get("BigFive_Extraversion", "3"))
        agree_desc = trait_descriptor(self.user_profile.get("BigFive_Agreeableness", "3"))
        neuro_desc = trait_descriptor(self.user_profile.get("BigFive_Neuroticism", "3"))

        # Summarize Big Five in plain text for the model’s reference:
        big_five_summary = f"""
- The student tends to be {openness_desc} in trying new ideas or experiences.
- The student has a {consc_desc} sense of organization and diligence.
- The student shows a {extra_desc} level of comfort in social or group settings.
- The student displays a {agree_desc} ability to cooperate or empathize with others.
- The student experiences {neuro_desc} emotional fluctuation (e.g., stress, worry).
"""

        # Reduced Ikigai references: we still have them in user_profile but won't highlight them as much here.
#         context_data = f"""
# Other private details (not to be revealed verbatim):
# - IkigaiFocus: {self.user_profile.get('IkigaiFocus', '')}  (Use sparingly if at all)
# - RecentProgress: {self.user_profile.get('RecentProgress', '')}
# """


        context_data = asyncio.run(run_pipeline(base_prompt, faiss_file_path=faiss_file_path))

        # Style instructions focusing on Big Five:
        style_instructions = (
            "You have hidden knowledge of the student's personality from the details above. "
            "Make suggestions around these traits (Openness, Conscientiousness, etc.) without stating numeric values. "
            "Use a friendly, brief tone with 'Why not...?' or open-ended questions. "
            "Keep answers concise, do not reveal trait names or scores. "
            "Lean heavily on the personality descriptors to shape your advice or challenges."
        )

        # Full system prompt ensures the model uses Big Five descriptors over Ikigai references.
        personalized_prompt = f"""You are a caring, adaptive assistant for a student.
Below is private context for your reference, answer based on the context, if the the provided infromation is not enough, say: I can not answer that question based on the information provided:

=== ADDITIONAL CONTEXT ===
{context_data}

Now, the user says:
{base_prompt}
"""
        return personalized_prompt

    def respond(self, base_prompt, faiss_file_path, temperature=0.9, top_p=1, max_tokens=512):
        """
        Generate a response from the model using a personalized prompt.

        :param base_prompt: The user's request or question.
        :param temperature: Sampling temperature for creativity.
        :param top_p: Nucleus sampling probability.
        :param max_tokens: Maximum number of tokens for the response.
        :return: The model's response as a string.
        """
        prompt = self.generate_prompt(base_prompt, faiss_file_path)
        print(prompt)
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True
        )

        response = ""
        for chunk in completion:
            if chunk.choices[0].delta.content is not None:
                response += chunk.choices[0].delta.content

        return response


# -------------------- UPDATED EXAMPLE USAGE --------------------

# 1. Define user-specific data (student context), but we'll rely more on the Big Five.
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

# # -------------------------------------------
# # A) BASIC USE CASE (SHORT, SUGGESTIVE REPLY)
# # -------------------------------------------
# base_prompt_1 = (
#     "I feel like I'm juggling too many tasks at once and can't keep up. "
#     "Could you give me a few simple tips to stay organized and less stressed?"
# )

# retriveing_prompt_1 = (
#     "Come with essential information to know about the user to help them?"
#     "Concerns: I feel like I'm juggling too many tasks at once and can't keep up. "
#     "Could you give me a few simple tips to stay organized and less stressed?"
# )

# response_1 = personalized_llama.respond(base_prompt_1)
# print("----- Basic Use Case (Stress & Organization Advice) -----")
# print(response_1)
# print()

# # -----------------------------------------------------------
# # B) CHALLENGE #1: Personality-Centric Neural Game
# # -----------------------------------------------------------
# challenge_prompt_1 = (
#     "I'd like a mini-challenge that helps me build better study habits. "
#     "Something fun that plays to my personality strengths and addresses my weaknesses."
# )
# response_2 = personalized_llama.respond(challenge_prompt_1)
# print("----- Challenge #1 (Personality-Centric Study Habits) -----")
# print(response_2)
# print()


