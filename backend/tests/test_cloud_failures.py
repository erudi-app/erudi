"""What a provider's error means for the user (``src.cloud.failures``)."""

import pytest

from src.cloud import failures
from src.cloud.failures import failure_of

pytestmark = pytest.mark.unit

KEY = "sk-very-secret-key-1234"
OVERFLOW = failures.CONTEXT_OVERFLOW


class SdkError(Exception):
    """The shape both SDKs give their errors."""

    def __init__(self, status=None, body=None, message=""):
        super().__init__(message)
        self.message = message
        self.status_code = status
        self.body = body


class APIConnectionError(SdkError):
    """Both SDKs name it so."""


def openai_error(status, message="", **fields):
    return SdkError(status, {"message": message, **fields}, message)


def anthropic_error(status, type_name, message=""):
    return SdkError(
        status, {"type": "error", "error": {"type": type_name, "message": message}}, message
    )


@pytest.mark.parametrize(
    "exc, kind",
    [
        (openai_error(401, "Incorrect API key", code="invalid_api_key"), failures.KEY_REFUSED),
        (anthropic_error(401, "authentication_error"), failures.KEY_REFUSED),
        (openai_error(403, "Country not supported"), failures.NOT_ALLOWED),
        (openai_error(402, "Payment required"), failures.NO_CREDIT),
        (openai_error(429, "", code="credit_balance_exhausted"), failures.NO_CREDIT),
        (openai_error(429, "", type="insufficient_quota"), failures.NO_CREDIT),
        (openai_error(429, "", code="project_spend_limit_exceeded"), failures.NO_CREDIT),
        (anthropic_error(402, "billing_error"), failures.NO_CREDIT),
        (
            anthropic_error(400, "invalid_request_error", "Your credit balance is too low to..."),
            failures.NO_CREDIT,
        ),
        # A sentence that says "quota" is not a code: this one is a rate limit.
        (openai_error(429, "You exceeded your current quota per minute"), failures.RATE_LIMITED),
        (anthropic_error(429, "rate_limit_error"), failures.RATE_LIMITED),
        (anthropic_error(529, "overloaded_error"), failures.OVERLOADED),
        (openai_error(503, "", code="server_is_overloaded"), failures.OVERLOADED),
        (openai_error(404, "The model does not exist"), failures.MODEL_GONE),
        (SdkError(302, None, "Redirect"), failures.UNREACHABLE),
        (APIConnectionError(message="Connection error."), failures.UNREACHABLE),
        (ConnectionResetError(), failures.UNREACHABLE),
        (openai_error(400, "Bad tool schema"), failures.REFUSED),
        # Inside a stream that started with a 200.
        (anthropic_error(200, "overloaded_error"), failures.OVERLOADED),
        (openai_error(None, "Rate limit", code=429), failures.RATE_LIMITED),
        (openai_error(None, "boom", type="server_error"), failures.OVERLOADED),
        (openai_error(None, "", code="vector_store_timeout"), failures.OVERLOADED),
        (openai_error(None, "Invalid prompt.", code="invalid_prompt"), failures.REFUSED),
        (anthropic_error(200, "invalid_request_error"), failures.REFUSED),
        (openai_error(None, "", code="invalid_api_key"), failures.KEY_REFUSED),
        # An overflow is one whatever came with it.
        (openai_error(None, "Too long.", code="context_length_exceeded"), OVERFLOW),
        (openai_error(500, "Too long.", code="context_length_exceeded"), OVERFLOW),
    ],
)
def test_kinds(exc, kind):
    assert failure_of(exc).kind == kind


@pytest.mark.parametrize(
    "exc, prompt, limit",
    [
        (
            openai_error(
                400,
                "This model's maximum context length is 8192 tokens. However, your messages "
                "resulted in 9001 tokens.",
                code="context_length_exceeded",
            ),
            9001,
            8192,
        ),
        (
            anthropic_error(
                400, "invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum"
            ),
            210000,
            200000,
        ),
        (
            openai_error(
                400, "too big", type="exceed_context_size_error", n_prompt_tokens=5000, n_ctx=4096
            ),
            5000,
            4096,
        ),
        (openai_error(400, "The context window was exceeded"), None, None),
    ],
)
def test_an_overflow_carries_the_figures_the_provider_gave(exc, prompt, limit):
    failure = failure_of(exc)
    assert failure.kind == failures.CONTEXT_OVERFLOW
    assert (failure.prompt_tokens, failure.context_tokens) == (prompt, limit)


def test_images_are_refused_only_by_a_request_that_had_some():
    exc = openai_error(400, "This model does not support image input")
    assert failure_of(exc, has_images=True).kind == failures.IMAGES_REFUSED
    assert failure_of(exc).kind == failures.REFUSED


@pytest.mark.parametrize(
    "status, sentence",
    [
        (400, "registry.ollama.ai/library/gemma:2b does not support tools"),
        (404, "No endpoints found that support tool use."),
        (400, '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser'),
    ],
)
def test_tools_are_refused_only_by_a_request_that_had_some(status, sentence):
    exc = openai_error(status, sentence)
    assert failure_of(exc, has_tools=True).kind == failures.TOOLS_REFUSED
    assert failure_of(exc).kind != failures.TOOLS_REFUSED


@pytest.mark.parametrize(
    "sentence, kind",
    [
        ("No endpoints found that support image input", failures.IMAGES_REFUSED),
        ("mock-blind is not a multimodal model", failures.IMAGES_REFUSED),
        ("Images are not supported by this model", failures.IMAGES_REFUSED),
        ("Image input is not enabled for this model", failures.IMAGES_REFUSED),
        ("This model does not support image_url content", failures.IMAGES_REFUSED),
        ("messages[0]: unknown variant `image_url`, expected `text`", failures.IMAGES_REFUSED),
        ("This model does not support images larger than 5 MB", failures.IMAGE_REJECTED),
        ("This model does not support images over 20 megapixels", failures.IMAGE_REJECTED),
        ("image exceeds 5 MB maximum: 6291456 bytes > 5242880 bytes", failures.IMAGE_REJECTED),
        ("image dimensions exceed max allowed size: 8000 pixels", failures.IMAGE_REJECTED),
        ("Could not process image", failures.IMAGE_REJECTED),
        ("Invalid MIME type. Only image types are supported.", failures.IMAGE_REJECTED),
        ("This model does not support image type image/tiff", failures.IMAGE_REJECTED),
        ("tool_use ids were found without tool_result after the image", failures.REFUSED),
    ],
)
def test_an_image_refused_is_not_a_model_without_images(sentence, kind):
    assert failure_of(openai_error(400, sentence), has_images=True).kind == kind


@pytest.mark.parametrize("status", [404, 500])
def test_a_model_without_images_is_one_whatever_the_status(status):
    """OpenRouter says it with a 404, llama-server with a 500."""
    exc = openai_error(status, "image input is not supported - hint: provide the mmproj")
    assert failure_of(exc, has_images=True).kind == failures.IMAGES_REFUSED


@pytest.mark.parametrize(
    "code, kind",
    [
        ("image_too_large", failures.IMAGE_REJECTED),
        ("invalid_image_format", failures.IMAGE_REJECTED),
        ("unsupported_image_media_type", failures.IMAGE_REJECTED),
        ("image_parse_error", failures.IMAGE_REJECTED),
        ("image_content_policy_violation", failures.REFUSED),
    ],
)
def test_an_image_refused_inside_a_stream(code, kind):
    assert failure_of(openai_error(None, "", code=code), has_images=True).kind == kind


@pytest.mark.parametrize(
    "body, kind",
    [
        ({"error": {"message": "The model `x` does not exist"}}, failures.MODEL_GONE),
        ({"error": {"code": "model_not_found", "message": ""}}, failures.MODEL_GONE),
        ({"error": {"type": "not_found_error", "message": "model: x"}}, failures.MODEL_GONE),
        ("<html>Not Found</html>", failures.WRONG_ADDRESS),
        (
            {"error": {"message": "This model is only supported in v1/responses and not in v1/c"}},
            failures.WRONG_ADDRESS,
        ),
    ],
)
def test_a_404_says_what_is_missing(body, kind):
    assert failure_of(failures.Refusal_Answer(404, body)).kind == kind


@pytest.mark.parametrize(
    "body",
    [
        {"detail": [{"loc": ["body", "max_tokens"], "msg": "Extra inputs are not permitted"}]},
        [{"error": {"message": "Unknown name max_tokens"}}],
        {"error": "max_tokens is not known here"},
    ],
)
def test_the_shapes_an_error_takes(body):
    failure = failure_of(failures.Refusal_Answer(422, body), optional_fields=("max_tokens",))
    assert failure.refused_field == "max_tokens"


def test_the_optional_field_that_was_refused_is_named():
    fields = ("stream_options", "reasoning_effort", "temperature")
    by_param = openai_error(400, "Unsupported value", param="reasoning_effort")
    by_sentence = openai_error(422, "Extra inputs are not permitted: stream_options")
    nested = openai_error(400, "Unsupported", param="stream_options.include_usage")
    assert failure_of(by_param, optional_fields=fields).refused_field == "reasoning_effort"
    assert failure_of(by_sentence, optional_fields=fields).refused_field == "stream_options"
    assert failure_of(nested, optional_fields=fields).refused_field == "stream_options"
    assert failure_of(openai_error(400, "Bad tools"), optional_fields=fields).refused_field is None


RESPONSES_FIELDS = ("reasoning.effort", "reasoning", "include", "temperature", "encrypted_content")


@pytest.mark.parametrize(
    "sentence, more, field",
    [
        # Words of the sentence, not fields.
        ("Invalid schema for function 'x': all fields must include a type", {}, None),
        ("Item 'rs_1' of type 'reasoning' was provided without its following item.", {}, None),
        ("The temperature of the room is not a number", {}, None),
        # Another field is pointed at.
        ("Supported values include 'a'.", {"param": "input[3].content"}, None),
        ("reasoning: no", {"param": "tools[0].parameters.properties.reasoning"}, None),
        # A field named as one.
        ("Unsupported parameter: 'include'", {}, "include"),
        ("temperature: Extra inputs are not permitted", {}, "temperature"),
        ("`temperature` is not supported", {}, "temperature"),
        ("This model does not support temperature", {}, "temperature"),
        ("Unsupported value", {"param": "reasoning.effort"}, "reasoning.effort"),
        ("Unsupported value", {"param": "include[0]"}, "include"),
        ("No", {"param": "input[3].encrypted_content"}, "encrypted_content"),
        (
            "The encrypted content for item rs_1 could not be verified.",
            {"code": "invalid_encrypted_content", "param": "input"},
            "encrypted_content",
        ),
    ],
)
def test_a_word_is_not_a_field(sentence, more, field):
    failure = failure_of(openai_error(400, sentence, **more), optional_fields=RESPONSES_FIELDS)
    assert failure.refused_field == field


def test_the_key_is_taken_out_of_what_the_provider_says():
    failure = failure_of(openai_error(401, f"Incorrect API key provided: {KEY}."), key=KEY)
    assert KEY not in failure.message
    assert "Incorrect API key provided" in failure.message


def test_a_bug_of_the_app_is_not_a_failure_of_the_provider():
    assert failure_of(TypeError("unexpected keyword argument")) is None


def test_a_long_page_of_html_is_cut():
    assert len(failure_of(openai_error(502, "<html>" + "x" * 5000)).message) <= 400
