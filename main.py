import os
from dotenv import load_dotenv
from agents import (
    Agent,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    function_tool,
)
# Load environment variables
load_dotenv()

# Load Gemini API key
gemini_api_key = os.getenv("GOOGLE_API_KEY")

# Setup OpenAI model using Gemini endpoint
client = AsyncOpenAI(
    api_key=gemini_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/")


model = OpenAIChatCompletionsModel(model="gemini-2.0-flash", openai_client=client)

# Function Tools
@function_tool
def get_career_road_map(career: str) -> str:
    """Returns a personalized career roadmap for the specified field."""
    return f"Here's a comprehensive roadmap to excel in the career of {career}."

@function_tool
def get_skill_agent(skill: str) -> str:
    """Suggests a learning path and resources to build a specific skill."""

    return f"Recommended steps and resources to master the skill: {skill}."

@function_tool
def get_job_agent(job: str) -> str:
    """Provides job role suggestions and preparation strategy."""
    return f"Suggested roles and preparation tips for job: {job}."


# Specialized Agents
CareerRoadmapAgent = Agent(
    name="Career Roadmap Expert",
    instructions="You are a domain expert in guiding users with structured and actionable career roadmaps based on their interests.",
    model=model,
    tools=[get_career_road_map],
)

SkillDevelopmentAgent = Agent(
    name="Skill Development Mentor",
    instructions="You specialize in crafting personalized skill-building strategies and growth plans for users based on their desired abilities.",
    model=model,
     tools=[get_skill_agent],
)

JobRecommendationAgent = Agent(
    name="Job Role Advisor",
    instructions="You assist users by recommending real-world job roles, current market demands, and career opportunities relevant to their goals.",
    model=model,
     tools=[get_job_agent],
)

# Central Routing Agent
triage:Agent = Agent(
    name="Smart Career Decision Assistant",
    instructions=(
               
          "You are the central Triage Agent responsible for intelligently routing user queries to the most suitable expert agent.\n\n"
          "Your primary role is to understand the user's intent and delegate the query accordingly:\n"
          "- If the user is asking about starting or progressing in a career (e.g., 'How do I become a software engineer?'), hand off to the 'Career Roadmap Expert'.\n"
          "- If the user wants to develop or enhance specific skills (e.g., 'What should I learn to become a UI/UX designer?'), hand off to the 'Skill Development Mentor'.\n"
          "- If the user is exploring job roles, market demand, or opportunities (e.g., 'What jobs are available for data analysts?'), hand off to the 'Job Role Advisor'.\n\n"
          "Your task is to interpret the query, detect the underlying goal, and trigger the handoff to the right agent who can provide detailed, domain-specific support.\n"
          "Respond only with the relevant agent’s answer. Do not provide answers directly unless absolutely necessary."


    ),
    model=model,
    handoffs=[CareerRoadmapAgent, SkillDevelopmentAgent, JobRecommendationAgent],
)


# Run Agent
query = input("Enter your Query: ")
result:Runner =Runner.run_sync(triage, query)
print(result.final_output)



