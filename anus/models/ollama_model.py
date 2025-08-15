"""
Ollama Model implementation for the ANUS framework.
"""

from typing import Dict, List, Any, Optional, Union, Callable
import json
import logging

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

from anus.models.base.base_model import BaseModel

class OllamaModel(BaseModel):
    """
    Ollama language model implementation.

    Provides integration with Ollama's API for text generation and embeddings.
    """

    def __init__(
        self,
        model_name: str = "llama2",
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        host: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize an OllamaModel instance.

        Args:
            model_name: The name of the Ollama model to use.
            temperature: Controls randomness in outputs. Lower values are more deterministic.
            max_tokens: Maximum number of tokens to generate.
            host: The host of the Ollama API. If None, it will use the default host.
            **kwargs: Additional model-specific parameters.
        """
        super().__init__(model_name, temperature, max_tokens, **kwargs)

        if not OLLAMA_AVAILABLE:
            logging.error("Ollama package not installed. Please install it with 'pip install ollama'.")
            raise ImportError("Ollama package not installed")

        self.host = host

        # Initialize client
        self.client = ollama.Client(host=self.host)

        # Set default embedding model
        self.embedding_model = kwargs.get("embedding_model", "llama2")

    def generate(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text based on a prompt using Ollama.

        Args:
            prompt: The text prompt for generation.
            system_message: Optional system message for the model.
            temperature: Controls randomness in outputs. Overrides instance value if provided.
            max_tokens: Maximum number of tokens to generate. Overrides instance value if provided.
            **kwargs: Additional Ollama-specific parameters.

        Returns:
            The generated text response.
        """
        # Prepare messages
        messages = []

        # Add system message if provided
        if system_message:
            messages.append({"role": "system", "content": system_message})

        # Add user message
        messages.append({"role": "user", "content": prompt})

        # Set parameters
        temp = temperature if temperature is not None else self.temperature

        options = {
            "temperature": temp
        }

        if max_tokens is not None:
            options["num_predict"] = max_tokens

        try:
            # Make the API call
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                options=options,
                **kwargs
            )

            # Extract and return the response text
            return response['message']['content']

        except Exception as e:
            logging.error(f"Error generating with Ollama: {e}")
            return f"Error: {str(e)}"

    def generate_with_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate text with tool calling capabilities.

        Args:
            prompt: The text prompt for generation.
            tools: List of tool schemas available for use.
            system_message: Optional system message for the model.
            temperature: Controls randomness in outputs. Overrides instance value if provided.
            max_tokens: Maximum number of tokens to generate. Overrides instance value if provided.
            **kwargs: Additional Ollama-specific parameters.

        Returns:
            A dictionary with the response and any tool calls.
        """
        # Prepare messages
        messages = []

        # Add system message if provided
        if system_message:
            messages.append({"role": "system", "content": system_message})

        # Add user message
        messages.append({"role": "user", "content": prompt})

        # Set parameters
        temp = temperature if temperature is not None else self.temperature

        options = {
            "temperature": temp
        }

        if max_tokens is not None:
            options["num_predict"] = max_tokens

        try:
            # Make the API call
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                tools=tools,
                options=options,
                **kwargs
            )

            # Extract response
            message = response['message']

            # Check for tool calls
            if 'tool_calls' in message and message['tool_calls']:
                tool_calls = []
                for tool_call in message['tool_calls']:
                    # Create a normalized tool call
                    normalized_tool_call = {
                        "id": tool_call['function']['name'],
                        "name": tool_call['function']['name'],
                        "arguments": tool_call['function']['arguments']
                    }
                    tool_calls.append(normalized_tool_call)

                return {
                    "content": message['content'],
                    "tool_calls": tool_calls
                }
            else:
                # No tool calls, just text
                return {
                    "content": message['content'],
                    "tool_calls": []
                }

        except Exception as e:
            logging.error(f"Error generating with tools using Ollama: {e}")
            return {
                "content": f"Error: {str(e)}",
                "tool_calls": []
            }

    def extract_json(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Extract structured JSON data based on a prompt.

        Args:
            prompt: The text prompt for extraction.
            schema: JSON schema describing the expected structure.
            system_message: Optional system message for the model.
            temperature: Controls randomness in outputs. Overrides instance value if provided.
            max_tokens: Maximum number of tokens to generate. Overrides instance value if provided.
            **kwargs: Additional Ollama-specific parameters.

        Returns:
            The extracted JSON data.
        """
        # Set default system message if not provided
        if not system_message:
            system_message = "Extract the requested information and respond only with a valid JSON object according to the specified schema. Do not include any other text."

        # Set parameters
        temp = temperature if temperature is not None else self.temperature

        options = {
            "temperature": temp
        }

        if max_tokens is not None:
            options["num_predict"] = max_tokens

        # Make the API call with response format JSON
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": f"Schema: {json.dumps(schema)}\n\nPrompt: {prompt}"}
                ],
                format='json',
                options=options,
                **kwargs
            )

            # Extract and parse the response
            content = response['message']['content']

            try:
                return json.loads(content)
            except json.JSONDecodeError:
                logging.error(f"Failed to parse JSON from response: {content}")
                return {"error": "Failed to parse JSON response"}

        except Exception as e:
            logging.error(f"Error extracting JSON with Ollama: {e}")
            return {"error": str(e)}

    def get_embedding(self, text: str, **kwargs) -> List[float]:
        """
        Generate an embedding vector for the given text.

        Args:
            text: The text to embed.
            **kwargs: Additional Ollama-specific parameters.

        Returns:
            The embedding vector as a list of floats.
        """
        try:
            response = self.client.embeddings(
                model=self.embedding_model,
                prompt=text,
                **kwargs
            )

            return response["embedding"]

        except Exception as e:
            logging.error(f"Error generating embedding with Ollama: {e}")
            return []
