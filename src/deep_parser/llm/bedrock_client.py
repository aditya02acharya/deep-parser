"""
AWS Bedrock client for Claude (text-only tasks).

Used for:
- Language detection
- Text validation
- Content summarization (when vision is not needed)

2026 Updates:
- Async support with semaphore-based rate limiting
- Better error handling
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Literal

import aioboto3
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, BotoCoreError

from deep_parser.config import get_settings

logger = logging.getLogger(__name__)

# Global semaphore for Bedrock rate limiting
_bedrock_semaphore: asyncio.Semaphore | None = None


def get_bedrock_semaphore() -> asyncio.Semaphore:
    """Get or create the global Bedrock API semaphore."""
    global _bedrock_semaphore
    if _bedrock_semaphore is None:
        settings = get_settings()
        max_concurrent = getattr(settings, "bedrock_max_concurrent", 10)
        _bedrock_semaphore = asyncio.Semaphore(max_concurrent)
        logger.info(f"Created Bedrock API semaphore with max_concurrent={max_concurrent}")
    return _bedrock_semaphore


class BedrockClient:
    """
    Client for AWS Bedrock Claude model.

    Used for text-only tasks where vision capabilities are not needed.
    """

    def __init__(
        self,
        region: str | None = None,
        profile: str | None = None,
        model_id: str | None = None,
    ):
        """
        Initialize Bedrock client.

        Args:
            region: AWS region (default from settings)
            profile: AWS profile name (default from settings)
            model_id: Bedrock model ID (default from settings)
        """
        settings = get_settings()

        self.region = region or settings.aws_region
        self.profile = profile or settings.aws_profile
        self.model_id = model_id or settings.bedrock_model_id

        # Configure retry behavior
        config = Config(
            region_name=self.region,
            retries={"max_attempts": 3, "mode": "standard"},
        )

        # Initialize session with profile if specified
        if self.profile:
            session = boto3.Session(profile_name=self.profile)
            self.client = session.client("bedrock-runtime", config=config)
        else:
            self.client = boto3.client("bedrock-runtime", config=config)

        # Async session (created on demand)
        self._async_session: aioboto3.Session | None = None

        logger.info(f"BedrockClient initialized with region: {self.region}, model: {self.model_id}")

    @property
    def async_session(self) -> aioboto3.Session:
        """Lazy-initialize async session."""
        if self._async_session is None:
            self._async_session = aioboto3.Session()
        return self._async_session

    def invoke(
        self,
        prompt: str,
        response_format: Literal["text", "json"] = "text",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict[str, Any] | str:
        """
        Invoke Bedrock Claude model.

        Args:
            prompt: Text prompt
            response_format: "text" or "json"
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response

        Returns:
            Response as dict (if JSON) or str (if text)
        """
        # Add JSON formatting instruction if needed
        if response_format == "json":
            prompt += "\n\nReturn ONLY valid JSON, no additional text."

        # Build request body
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }

        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(request_body),
            )

            # Parse response
            response_body = json.loads(response["body"].read().decode("utf-8"))
            content = response_body["content"][0]["text"]

            if response_format == "json":
                import json as json_lib
                try:
                    return json_lib.loads(content)
                except json_lib.JSONDecodeError:
                    # Try to find JSON in the response
                    start = content.find("{")
                    end = content.rfind("}") + 1
                    if start >= 0 and end > start:
                        return json_lib.loads(content[start:end])
                    raise ValueError(f"Failed to parse JSON from response: {content}")

            return content

        except ClientError as e:
            logger.error(f"Bedrock API error: {e}")
            raise
        except BotoCoreError as e:
            logger.error(f"Bedrock core error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in Bedrock request: {e}")
            raise

    def detect_language(self, text: str, sample_size: int = 1000) -> dict:
        """
        Detect the primary language of text.

        Args:
            text: Text to analyze
            sample_size: Number of characters to sample

        Returns:
            Language detection result
        """
        # Sample text to avoid token limits
        sample = text[:sample_size] if len(text) > sample_size else text

        prompt = f"""Detect the primary language of the following text.

Respond with JSON:
{{
  "language": "primary language code (e.g., 'en', 'es', 'fr', 'de', 'zh', 'ja')",
  "language_name": "full language name",
  "confidence": 0.95,
  "is_mixed": false
}}

Text to analyze:
{sample}
"""

        result = self.invoke(prompt, response_format="json")
        return result

    def validate_extraction(self, content: str, content_type: str = "text") -> dict:
        """
        Validate extracted content for quality issues.

        Args:
            content: Extracted content
            content_type: Type of content ("text", "table", "image")

        Returns:
            Validation result
        """
        prompt = f"""Validate the quality of this extracted {content_type} content.

Check for:
- Garbled or corrupted text
- Obvious extraction errors
- Missing content indicators
- Formatting issues

Respond with JSON:
{{
  "is_valid": true,
  "confidence": 0.9,
  "issues": ["list of any issues found"],
  "recommendation": "use|retry|manual_review"
}}

Content to validate:
{content[:2000]}
"""

        result = self.invoke(prompt, response_format="json")
        return result

    def summarize_content(self, content: str, max_length: int = 200) -> str:
        """
        Summarize content for RAG metadata.

        Args:
            content: Content to summarize
            max_length: Maximum summary length

        Returns:
            Content summary
        """
        prompt = f"""Summarize the following content in {max_length} characters or less.

Focus on:
- Main topics covered
- Key information
- Purpose of the content

Summary:

{content[:3000]}
"""

        result = self.invoke(prompt, response_format="text")
        return result.strip()

    def detect_document_type(self, content: str) -> dict:
        """
        Detect document type from content.

        Args:
            content: Sample of document content

        Returns:
            Document type detection result
        """
        prompt = f"""Analyze this document content and identify its type.

Common types:
- academic_paper (research paper, citations, abstract)
- report (business report, executive summary)
- presentation (slides, bullet points)
- manual (technical documentation, instructions)
- legal (contracts, legal language)
- financial (financial statements, tables)
- other (describe)

Respond with JSON:
{{
  "document_type": "type",
  "confidence": 0.9,
  "indicators": ["list of indicators"]
}}

Content:
{content[:2000]}
"""

        result = self.invoke(prompt, response_format="json")
        return result

    def health_check(self) -> bool:
        """
        Check if the Bedrock service is healthy.

        Returns:
            True if service is responsive
        """
        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": "Hello"}],
                }),
            )
            return response is not None
        except Exception as e:
            logger.error(f"Bedrock health check failed: {e}")
            return False

    def batch_detect_languages(self, texts: list[str]) -> list[dict]:
        """
        Detect languages for multiple text samples.

        Args:
            texts: List of text samples

        Returns:
            List of language detection results
        """
        results = []
        for text in texts:
            try:
                result = self.detect_language(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to detect language: {e}")
                results.append({
                    "language": "unknown",
                    "confidence": 0.0,
                    "error": str(e),
                })
        return results

    def extract_entities(self, text: str) -> dict:
        """
        Extract named entities from text.

        Args:
            text: Text to analyze

        Returns:
            Extracted entities (people, organizations, locations, dates)
        """
        prompt = f"""Extract named entities from this text.

Find:
- People/Persons
- Organizations
- Locations
- Dates/Times
- Numbers/Measurements

Respond with JSON:
{{
  "entities": {{
    "people": ["list"],
    "organizations": ["list"],
    "locations": ["list"],
    "dates": ["list"],
    "numbers": ["list"]
  }}
}}

Text:
{text[:2000]}
"""

        result = self.invoke(prompt, response_format="json")
        return result

    def classify_content(self, text: str) -> dict:
        """
        Classify content by type and topic.

        Args:
            text: Text to classify

        Returns:
            Content classification result
        """
        prompt = f"""Classify this content by type and topic.

Types: narrative, technical, legal, financial, instructional, conversational
Topics: business, technology, science, health, finance, legal, other

Respond with JSON:
{{
  "content_type": "type",
  "primary_topic": "topic",
  "secondary_topics": ["topics"],
  "confidence": 0.9
}}

Text:
{text[:2000]}
"""

        result = self.invoke(prompt, response_format="json")
        return result

    # ========== Async Methods ==========

    async def ainvoke(
        self,
        prompt: str,
        response_format: Literal["text", "json"] = "text",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict[str, Any] | str:
        """
        Async invoke Bedrock Claude model with rate limiting.

        Args:
            prompt: Text prompt
            response_format: "text" or "json"
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            semaphore: Optional semaphore for rate limiting

        Returns:
            Response as dict (if JSON) or str (if text)
        """
        # Use provided semaphore or global one
        if semaphore is None:
            semaphore = get_bedrock_semaphore()

        async with semaphore:
            return await self._ainvoke_impl(
                prompt=prompt,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    async def _ainvoke_impl(
        self,
        prompt: str,
        response_format: Literal["text", "json"] = "text",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict[str, Any] | str:
        """Internal async implementation without semaphore handling."""
        # Add JSON formatting instruction if needed
        if response_format == "json":
            prompt += "\n\nReturn ONLY valid JSON, no additional text."

        # Build request body
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }

        try:
            async with self.async_session.client(
                "bedrock-runtime",
                region_name=self.region,
            ) as client:
                response = await client.invoke_model(
                    modelId=self.model_id,
                    body=json.dumps(request_body),
                )

                # Parse response
                response_body = json.loads(await response["body"].read())
                content = response_body["content"][0]["text"]

                if response_format == "json":
                    try:
                        return json.loads(content)
                    except json.JSONDecodeError:
                        start = content.find("{")
                        end = content.rfind("}") + 1
                        if start >= 0 and end > start:
                            return json.loads(content[start:end])
                        raise ValueError(f"Failed to parse JSON from response: {content}")

                return content

        except ClientError as e:
            logger.error(f"Bedrock async API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in async Bedrock request: {e}")
            raise

    async def adetect_language(
        self, text: str, sample_size: int = 1000,
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict:
        """Async version of detect_language with rate limiting."""
        sample = text[:sample_size] if len(text) > sample_size else text

        prompt = f"""Detect the primary language of the following text.

Respond with JSON:
{{
  "language": "primary language code (e.g., 'en', 'es', 'fr', 'de', 'zh', 'ja')",
  "language_name": "full language name",
  "confidence": 0.95,
  "is_mixed": false
}}

Text to analyze:
{sample}
"""

        result = await self.ainvoke(prompt, response_format="json", semaphore=semaphore)
        return result

    async def avalidate_extraction(
        self, content: str, content_type: str = "text",
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict:
        """Async version of validate_extraction with rate limiting."""
        prompt = f"""Validate the quality of this extracted {content_type} content.

Check for:
- Garbled or corrupted text
- Obvious extraction errors
- Missing content indicators
- Formatting issues

Respond with JSON:
{{
  "is_valid": true,
  "confidence": 0.9,
  "issues": ["list of any issues found"],
  "recommendation": "use|retry|manual_review"
}}

Content to validate:
{content[:2000]}
"""

        result = await self.ainvoke(prompt, response_format="json", semaphore=semaphore)
        return result

    async def batch_adetect_languages(
        self,
        texts: list[str],
        semaphore: asyncio.Semaphore | None = None,
    ) -> list[dict]:
        """
        Detect languages for multiple text samples in parallel.

        Args:
            texts: List of text samples
            semaphore: Optional semaphore for rate limiting

        Returns:
            List of language detection results
        """
        if semaphore is None:
            semaphore = get_bedrock_semaphore()

        tasks = [
            self._adetect_language_with_error_handling(
                text=text, semaphore=semaphore
            )
            for text in texts
        ]

        results = await asyncio.gather(*tasks)
        return results

    async def _adetect_language_with_error_handling(
        self, text: str, semaphore: asyncio.Semaphore,
    ) -> dict:
        """Detect language with error handling."""
        try:
            return await self.adetect_language(text, semaphore=semaphore)
        except Exception as e:
            logger.error(f"Failed to detect language: {e}")
            return {
                "language": "unknown",
                "confidence": 0.0,
                "error": str(e),
            }
