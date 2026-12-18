import os
import random
import time as _time
import json
import re
import asyncio
import hashlib
import threading
from collections import Counter
from datetime import datetime
from flask import Flask, request, render_template, make_response, redirect, url_for, flash, jsonify
from flask_login import login_required, current_user
from openai import OpenAI
from anthropic import Anthropic

from processing import (
    extract_audio_and_frames,
    extract_audio_and_frames_from_file,
    transcribe_audio,
    analyze_frames_batch,
    download_video,
    probe_duration,
    extract_audio,
    scene_change_times,
    motion_event_times,
    extract_frames_at_times,
    is_blurry,
    dedupe_frames_by_phash,
    keep_text_heavy_frames,
    extract_frames_uniform,
    _ensure_dirs,
    extract_video_metadata,
    analyze_save_metrics
)
from rag_helper import retrieve_smart_context, retrieve_all_context
from cache_manager import AnalysisCache, PdfCache
from analysis_optimization import intelligent_frame_extraction, parallel_video_processing, optimize_frame_selection
from audio_analysis import enhanced_audio_analysis, ViralSoundDetector
from performance_tracker import AnalysisPerformanceTracker
from models import db, User, Analysis, ReviewFeedback, HookPattern, init_db
from auth import auth_bp, init_auth

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB max upload
UPLOAD_DIR = os.path.abspath('uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.webm', '.mkv'}
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=600.0)
claude_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Initialize database and authentication
init_db(app)
init_auth(app)
app.register_blueprint(auth_bp)

# Initialize optimization components
cache = AnalysisCache()
tracker = AnalysisPerformanceTracker()
pdf_cache = PdfCache()  # Persistent PDF cache that survives server restarts

# Purge media files older than 24 hours on startup
try:
    from processing import purge_old_media
    purge_old_media(max_age_hours=24)
except Exception as e:
    print(f"[CLEANUP] Startup purge failed: {e}")

try:
    from gemini_video import is_gemini_available
    if is_gemini_available():
        print("[STARTUP] Gemini video analysis: AVAILABLE")
    else:
        print("[STARTUP] Gemini video analysis: not configured (no GOOGLE_API_KEY)")
except ImportError:
    print("[STARTUP] Gemini video analysis: not available (missing google-generativeai)")

# In-memory progress tracker: {analysis_id: {stage, detail, percent, updated_at, preview}}
analysis_progress = {}

def update_progress(analysis_id, stage, detail="", percent=0, preview_data=None):
    """Update the in-memory progress tracker for a running analysis."""
    if analysis_id:
        existing = analysis_progress.get(analysis_id, {})
        existing_preview = existing.get('preview', {})
        if preview_data:
            existing_preview.update(preview_data)
        analysis_progress[analysis_id] = {
            'stage': stage,
            'detail': detail,
            'percent': percent,
            'updated_at': _time.time(),
            'preview': existing_preview
        }

print("[INFO] Optimization components initialized: cache, tracker, pdf_cache")
print("[INFO] Database and authentication initialized")


# Custom Jinja filter to convert markdown-style bold to HTML
@app.template_filter('markdown_bold')
def markdown_bold_filter(text, color='#fff'):
    """Convert **text** to <strong>text</strong>"""
    if not text:
        return text
    # Use regex to properly match **text** patterns
    import re
    pattern = r'\*\*([^*]+)\*\*'
    replacement = f'<strong style="color: {color};">\\1</strong>'
    return re.sub(pattern, replacement, str(text))


def validate_dependencies():
    """Check if all required dependencies are available"""
    missing_deps = []

    try:
        from pypdf import PdfReader
    except ImportError:
        missing_deps.append("pypdf (for PDF processing)")

    try:
        from openai import OpenAI
    except ImportError:
        missing_deps.append("openai")

    try:
        from anthropic import Anthropic
    except ImportError:
        missing_deps.append("anthropic")

    if not os.getenv("OPENAI_API_KEY"):
        missing_deps.append("OPENAI_API_KEY environment variable")

    if not os.getenv("ANTHROPIC_API_KEY"):
        missing_deps.append("ANTHROPIC_API_KEY environment variable")

    if missing_deps:
        print(f"WARNING: Missing dependencies: {', '.join(missing_deps)}")
        print("Some features may not work properly.")

    return len(missing_deps) == 0


def _api_retry(callable_fn, *args, **kwargs):
    max_tries = 4
    base = 1.25
    for attempt in range(1, max_tries + 1):
        try:
            return callable_fn(*args, **kwargs)
        except Exception as e:
            if attempt == max_tries:
                raise
            sleep_s = (base ** attempt) + random.uniform(0, 0.5)
            print(f"[retry] API call failed ({attempt}/{max_tries}): {e}. Retrying in {sleep_s:.1f}s")
            _time.sleep(sleep_s)


def _filter_caption_text(text_hooks, transcript):
    """
    Filter out text that's likely captions (matches transcript) from text hooks.
    Only keep text that's DIFFERENT from transcript (actual text overlays).

    Args:
        text_hooks: List of text hooks extracted from frames
        transcript: Full transcript text

    Returns:
        Filtered list of text hooks (captions removed)
    """
    if not text_hooks or not transcript:
        return text_hooks

    filtered_hooks = []
    transcript_lower = transcript.lower()

    for hook in text_hooks:
        # Extract just the text part (before any timestamp or description)
        # Format might be: '"text here" (0-3s)' or just 'text here'
        hook_text = hook.split('(')[0].strip(' "\'')

        # Skip if empty after cleaning
        if not hook_text or len(hook_text) < 3:
            continue

        # Check if this text appears in transcript (likely a caption)
        if hook_text.lower() in transcript_lower:
            # This is likely a caption, not a text hook
            print(f"[FILTER] Removed caption text: '{hook_text}' (found in transcript)")
            continue

        # Also check for single words that are too common (filler words from captions)
        if len(hook_text.split()) == 1 and hook_text.lower() in ['be', 'not', 'from', 'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'can', 'may', 'might', 'must']:
            print(f"[FILTER] Removed common word: '{hook_text}' (likely caption fragment)")
            continue

        # Keep this as a real text hook
        filtered_hooks.append(hook)

    return filtered_hooks


def parse_delimited_response(response_text, transcript=''):
    """
    Parse delimiter-based response format into structured data.
    This replaces JSON parsing with 100% reliable delimiter parsing.

    Args:
        response_text: The GPT response with === delimiters
        transcript: Video transcript to filter caption text from hooks

    Format:
    ===SECTION_NAME===
    content here

    ===NEXT_SECTION===
    more content
    """
    sections = {}
    current_section = None
    current_content = []

    lines = response_text.split('\n')

    for line in lines:
        # Check if this is a section delimiter
        if line.strip().startswith('===') and line.strip().endswith('==='):
            # Save previous section if exists
            if current_section and current_section != 'END':
                sections[current_section] = '\n'.join(current_content).strip()

            # Start new section
            section_name = line.strip().strip('=').strip()
            if section_name != 'END':
                current_section = section_name
                current_content = []
        else:
            # Add line to current section
            if current_section:
                current_content.append(line)

    # Save last section
    if current_section and current_section != 'END':
        sections[current_section] = '\n'.join(current_content).strip()

    # Log all parsed sections for debugging
    print(f"[PARSER] Parsed {len(sections)} sections: {list(sections.keys())}")
    if 'SIMPLE_VIEW' in sections:
        sv_content = sections['SIMPLE_VIEW']
        print(f"[SIMPLE_VIEW] Section found ({len(sv_content)} chars)")
        print(f"[SIMPLE_VIEW] First 200 chars: {sv_content[:200]}")
    else:
        print(f"[SIMPLE_VIEW] Section NOT found in response")

    # Parse SCORES section specially (convert to dict with integers)
    scores = {}
    if 'SCORES' in sections:
        print(f"[SCORES] Raw SCORES section content:\n{sections['SCORES']}")
        for line in sections['SCORES'].split('\n'):
            if ':' in line and not line.strip().startswith('IMPORTANT') and not line.strip().startswith('Example') and not line.strip().startswith('Use the'):
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                # Extract number from value
                import re
                match = re.search(r'(\d+)', value)
                if match:
                    scores[key] = int(match.group(1))
                    print(f"[SCORES] Parsed {key}: {scores[key]}")
                else:
                    scores[key] = 5  # Default score
                    print(f"[SCORES] Using default for {key}: 5 (couldn't extract number from '{value}')")

    # Parse EXACT_HOOK_BREAKDOWN into dict
    exact_hook = {}
    if 'EXACT_HOOK_BREAKDOWN' in sections:
        for line in sections['EXACT_HOOK_BREAKDOWN'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                exact_hook[key.strip()] = value.strip()

    # Parse TIMING_MASTERY into dict
    timing = {}
    if 'TIMING_MASTERY' in sections:
        for line in sections['TIMING_MASTERY'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                timing[key.strip()] = value.strip()

    # Parse REPLICATION_FORMULA into structured dict with multi-line support
    replication = {}
    if 'REPLICATION_FORMULA' in sections:
        content = sections['REPLICATION_FORMULA']
        lines = content.split('\n')

        # Top-level keys that signal a new field (everything else is continuation)
        top_level_keys = {'formula_name', 'hook_formula', 'hook_format_context',
                          'auto_question', 'invariant', 'free_to_vary',
                          'ceiling_lever', 'why_it_works', 'execution_notes',
                          'sample_execution', 'text_template', 'visual_requirements',
                          'structure', 'new_video_script', 'scenarios_for_same_niche'}
        # Keys whose values are multi-line blocks (colons inside should not start new keys)
        block_keys = {'sample_execution', 'text_template', 'new_video_script',
                      'scenarios_for_same_niche', 'execution_notes'}

        current_key = None
        current_value = []

        for line in lines:
            # Check if this line starts a new top-level key
            is_new_key = False
            if ':' in line and not line.strip().startswith('**') and not line.strip().startswith('-'):
                candidate_key = line.split(':', 1)[0].strip()
                if candidate_key in top_level_keys:
                    is_new_key = True
                elif current_key not in block_keys:
                    is_new_key = True

            if is_new_key:
                if current_key:
                    value_text = '\n'.join(current_value).strip()
                    if current_key == 'scenarios_for_same_niche':
                        scenarios = []
                        scenario_blocks = value_text.split('**Scenario')
                        for block in scenario_blocks:
                            if block.strip():
                                scenarios.append('**Scenario' + block.strip())
                        replication[current_key] = scenarios if scenarios else [value_text]
                    else:
                        replication[current_key] = value_text

                key, value = line.split(':', 1)
                current_key = key.strip()
                current_value = [value.strip()] if value.strip() else []
            else:
                if current_key:
                    current_value.append(line)
                elif line.strip():
                    current_value.append(line)

        if current_key:
            value_text = '\n'.join(current_value).strip()
            if current_key == 'scenarios_for_same_niche':
                scenarios = []
                scenario_blocks = value_text.split('**Scenario')
                for block in scenario_blocks:
                    if block.strip():
                        scenarios.append('**Scenario' + block.strip())
                replication[current_key] = scenarios if scenarios else [value_text]
            else:
                replication[current_key] = value_text

        # Normalize: set unified 'script' key
        if 'sample_execution' in replication:
            replication['script'] = replication['sample_execution']
            replication['script_type'] = 'sample'
        elif 'new_video_script' in replication:
            replication['script'] = replication['new_video_script']
            replication['script_type'] = 'new'
        elif 'text_template' in replication:
            replication['script'] = replication['text_template']
            replication['script_type'] = 'new'

    # Parse ALL_HOOKS sections into a combined dict
    all_hooks = {}

    def _parse_hooks_with_suggestions(raw_text):
        hooks = []
        suggestions = []
        formula = None
        in_suggestions = False
        for line in raw_text.split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.lower().startswith('hook_suggestions:'):
                in_suggestions = True
                continue
            # Check for formula lines
            is_formula = False
            for prefix in ('text_hook_formula:', 'visual_hook_formula:', 'verbal_hook_formula:'):
                if stripped.lower().startswith(prefix):
                    val = stripped[len(prefix):].strip()
                    if val.lower() not in ('none', 'none.', 'n/a', ''):
                        formula = val
                    is_formula = True
                    break
            if is_formula:
                continue
            # Skip instruction/label lines from the prompt
            if stripped.lower().startswith('only list') or stripped.lower().startswith('not all text') or stripped.lower().startswith('do not') or stripped.lower().startswith('weight check') or stripped.lower().startswith('promises,'):
                continue
            # Capture hook/suggestion content (with or without dash prefix)
            item = stripped.lstrip('- ').strip()
            if item and len(item) > 2:
                if in_suggestions:
                    suggestions.append(item)
                else:
                    hooks.append(item)
        return hooks, suggestions, formula

    if 'ALL_HOOKS_TEXT' in sections:
        hooks, suggestions, formula = _parse_hooks_with_suggestions(sections['ALL_HOOKS_TEXT'])
        filtered_hooks = _filter_caption_text(hooks, transcript)
        all_hooks['text_hooks'] = filtered_hooks
        all_hooks['text_hook_suggestions'] = suggestions
        if formula:
            all_hooks['text_hook_formula'] = formula
        print(f"[HOOKS] Text: {len(filtered_hooks)} hooks, {len(suggestions)} suggestions, formula={'yes' if formula else 'no'}")
        if len(hooks) != len(filtered_hooks):
            print(f"[HOOKS] Filtered {len(hooks) - len(filtered_hooks)} caption texts from text hooks")
    else:
        print(f"[HOOKS] ALL_HOOKS_TEXT section not found in response")

    if 'ALL_HOOKS_VISUAL' in sections:
        hooks, suggestions, formula = _parse_hooks_with_suggestions(sections['ALL_HOOKS_VISUAL'])
        all_hooks['visual_hooks'] = hooks
        all_hooks['visual_hook_suggestions'] = suggestions
        if formula:
            all_hooks['visual_hook_formula'] = formula
        print(f"[HOOKS] Visual: {len(hooks)} hooks, {len(suggestions)} suggestions, formula={'yes' if formula else 'no'}")
    else:
        print(f"[HOOKS] ALL_HOOKS_VISUAL section not found in response")

    if 'ALL_HOOKS_VERBAL' in sections:
        hooks, suggestions, formula = _parse_hooks_with_suggestions(sections['ALL_HOOKS_VERBAL'])
        all_hooks['verbal_hooks'] = hooks
        all_hooks['verbal_hook_suggestions'] = suggestions
        if formula:
            all_hooks['verbal_hook_formula'] = formula
        print(f"[HOOKS] Verbal: {len(hooks)} hooks, {len(suggestions)} suggestions, formula={'yes' if formula else 'no'}")
    else:
        print(f"[HOOKS] ALL_HOOKS_VERBAL section not found in response")

    if 'ALL_HOOKS_PSYCHOLOGICAL' in sections:
        hooks = [line.strip('- ').strip() for line in sections['ALL_HOOKS_PSYCHOLOGICAL'].split('\n') if line.strip().startswith('-')]
        all_hooks['psychological_hooks'] = hooks

    # Parse KNOWLEDGE_PATTERNS_APPLIED into list
    knowledge_patterns = []
    if 'KNOWLEDGE_PATTERNS_APPLIED' in sections:
        knowledge_patterns = [line.strip('- ').strip() for line in sections['KNOWLEDGE_PATTERNS_APPLIED'].split('\n') if line.strip().startswith('-')]

    # Parse FORMAT_MATCH into dict (only present when a match was found)
    format_match = {}
    if 'FORMAT_MATCH' in sections:
        for line in sections['FORMAT_MATCH'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower().replace(' ', '_')
                if key in ('reference_video', 'similarity', 'execution_gaps',
                           'advantages', 'recommendations', 'performance_explanation'):
                    format_match[key] = value.strip()

    # Parse HOOK_MECHANISMS into structured data
    hook_mechanisms = {}
    if 'HOOK_MECHANISMS' in sections:
        raw = sections['HOOK_MECHANISMS']
        hooks_list = []
        current_hook = None
        current_layers = []
        format_hook_fit = ""

        for line in raw.split('\n'):
            stripped = line.strip()
            if stripped.startswith('hook:'):
                if current_hook:
                    hooks_list.append({'hook': current_hook, 'layers': current_layers})
                current_hook = stripped.split(':', 1)[1].strip()
                current_layers = []
            elif stripped.startswith('- mechanism:'):
                current_layers.append({'mechanism': stripped.split(':', 1)[1].strip()})
            elif stripped.startswith('loop:') and current_layers:
                current_layers[-1]['loop'] = stripped.split(':', 1)[1].strip()
            elif stripped.startswith('target:') and current_layers:
                current_layers[-1]['target'] = stripped.split(':', 1)[1].strip()
            elif stripped.startswith('comment_driver:') and current_layers:
                current_layers[-1]['comment_driver'] = stripped.split(':', 1)[1].strip()
            elif stripped.startswith('format_hook_fit:'):
                format_hook_fit = stripped.split(':', 1)[1].strip()
            elif not stripped.startswith(('hook:', 'layers:', '-')) and format_hook_fit:
                format_hook_fit += ' ' + stripped

        if current_hook:
            hooks_list.append({'hook': current_hook, 'layers': current_layers})

        hook_mechanisms = {
            'hooks': hooks_list,
            'format_hook_fit': format_hook_fit.strip(),
        }

    # Parse CONTENT_GOAL into structured dict
    content_goal = {}
    if 'CONTENT_GOAL' in sections:
        for line in sections['CONTENT_GOAL'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower().replace(' ', '_')
                value = value.strip()
                if key in ('goal_type', 'confidence', 'evidence', 'sales_channel', 'product_info', 'selling_signals'):
                    content_goal[key] = value

    # Parse WHAT_TO_TRY_INSTEAD (underperforming video alternative to replication formula)
    what_to_try = {}
    if 'WHAT_TO_TRY_INSTEAD' in sections:
        content = sections['WHAT_TO_TRY_INSTEAD']
        lines = content.split('\n')
        try_keys = {'salvage_option', 'pivot_format', 'sample_execution', 'text_template',
                    'why_original_failed', 'key_difference'}
        block_keys_try = {'sample_execution', 'text_template'}

        current_key = None
        current_value = []

        for line in lines:
            is_new_key = False
            if ':' in line and not line.strip().startswith('**') and not line.strip().startswith('-'):
                candidate_key = line.split(':', 1)[0].strip()
                if candidate_key in try_keys:
                    is_new_key = True
                elif current_key not in block_keys_try:
                    is_new_key = True

            if is_new_key:
                if current_key:
                    what_to_try[current_key] = '\n'.join(current_value).strip()
                key, value = line.split(':', 1)
                current_key = key.strip()
                current_value = [value.strip()] if value.strip() else []
            else:
                if current_key:
                    current_value.append(line)

        if current_key:
            what_to_try[current_key] = '\n'.join(current_value).strip()

        if 'sample_execution' in what_to_try:
            what_to_try['script'] = what_to_try['sample_execution']
            what_to_try['script_type'] = 'alternative'

    # Parse FORMAT_FINGERPRINT into dict
    format_fingerprint = {}
    if 'FORMAT_FINGERPRINT' in sections:
        for line in sections['FORMAT_FINGERPRINT'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower().replace(' ', '_')
                value = value.strip()
                if key in ('hook_type', 'structure', 'pacing', 'text_strategy',
                           'audio_approach', 'content_format', 'payoff_type', 'format_summary'):
                    format_fingerprint[key] = value

    # Parse SIMPLE_VIEW into structured dict
    simple_view_data = {}
    if 'SIMPLE_VIEW' in sections:
        sv_fields = {}
        for line in sections['SIMPLE_VIEW'].split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                if value:
                    sv_fields[key] = value

        simple_view_data['short_answer'] = sv_fields.get('short_answer', '')
        simple_view_data['explanation'] = [
            sv_fields.get('explanation_p1', ''),
            sv_fields.get('explanation_p2', ''),
            sv_fields.get('explanation_p3', ''),
        ]
        simple_view_data['explanation'] = [p for p in simple_view_data['explanation'] if p]

        moments = []
        for i in range(1, 10):
            ts = sv_fields.get(f'moment_{i}_ts', '')
            quote = sv_fields.get(f'moment_{i}_quote', '')
            job = sv_fields.get(f'moment_{i}_job', '')
            if ts or quote:
                moments.append({'timestamp': ts, 'quote_or_text': quote, 'job': job})
        simple_view_data['moments'] = moments

        simple_view_data['script_template'] = sv_fields.get('script_template', '')
        simple_view_data['keep_vs_change'] = sv_fields.get('keep_vs_change', '')

        tests = []
        for i in range(1, 10):
            title = sv_fields.get(f'test_{i}_title', '')
            why = sv_fields.get(f'test_{i}_why', '')
            example = sv_fields.get(f'test_{i}_example', '')
            if title:
                tests.append({'title': title, 'why': why, 'example': example})
        simple_view_data['tests'] = tests
        print(f"[SIMPLE_VIEW] Parsed fields: short_answer={bool(simple_view_data.get('short_answer'))}, "
              f"explanation_count={len(simple_view_data.get('explanation', []))}, "
              f"moments={len(simple_view_data.get('moments', []))}, "
              f"script_template={bool(simple_view_data.get('script_template'))}, "
              f"tests={len(simple_view_data.get('tests', []))}")
        print(f"[SIMPLE_VIEW] Raw sv_fields keys: {list(sv_fields.keys())}")

    # Determine which section types were used (underperforming vs standard)
    is_underperforming = 'WHY_IT_UNDERPERFORMED' in sections
    has_what_to_try = 'WHAT_TO_TRY_INSTEAD' in sections

    # Return structured data in the same format template expects
    return {
        'what_this_video_is': sections.get('WHAT_THIS_VIDEO_IS', ''),
        'why_it_performed': sections.get('WHY_IT_PERFORMED') or sections.get('WHY_IT_UNDERPERFORMED', ''),
        'performance_section_type': 'underperformed' if is_underperforming else 'performed',
        'all_hooks_identified': all_hooks,
        'exact_hook_breakdown': exact_hook,
        'replication_formula': what_to_try if has_what_to_try else replication,
        'replication_section_type': 'what_to_try' if has_what_to_try else 'replication',
        'improvements': sections.get('WHAT_TO_IMPROVE') or sections.get('IMPROVEMENTS', ''),
        'viral_mechanics': sections.get('VIRAL_MECHANICS', ''),
        'scores': scores,
        'timing_mastery': timing,
        'performance_prediction': sections.get('PERFORMANCE_PREDICTION', ''),
        'follow_up_ideas': sections.get('FOLLOW_UP_IDEAS', ''),
        'knowledge_patterns_applied': knowledge_patterns,
        'format_fingerprint': format_fingerprint,
        'format_match': format_match if format_match else None,
        'hook_mechanisms': hook_mechanisms,
        'content_goal': content_goal,
        'simple_view': simple_view_data,

        # Also include as single field for compatibility
        'analysis': sections.get('WHAT_THIS_VIDEO_IS', ''),
        'performance_deep_dive': sections.get('WHY_IT_PERFORMED') or sections.get('WHY_IT_UNDERPERFORMED', ''),
    }


def escape_unescaped_quotes_in_json(json_str):
    """
    Aggressively escape unescaped quotes within JSON string values.

    This handles cases where Claude includes quotes like:
    "text": "She said "hello" to me"

    And converts it to:
    "text": "She said \"hello\" to me"
    """
    result = []
    in_string = False
    in_value = False  # Track if we're in a value vs a key
    escape_next = False
    i = 0

    while i < len(json_str):
        char = json_str[i]

        # Handle already-escaped characters
        if escape_next:
            result.append(char)
            escape_next = False
            i += 1
            continue

        if char == '\\':
            escape_next = True
            result.append(char)
            i += 1
            continue

        # Handle quotes
        if char == '"':
            if not in_string:
                # Starting a string (either key or value)
                in_string = True
                result.append(char)
            else:
                # Ending a string - but is it really the end?
                # Look ahead to see what's next
                next_chars = json_str[i+1:i+10].lstrip()

                # If next char is : then we just finished a key
                if next_chars.startswith(':'):
                    in_string = False
                    in_value = False  # About to start a value
                    result.append(char)
                # If next char is , or } or ] then we finished a value
                elif next_chars.startswith(',') or next_chars.startswith('}') or next_chars.startswith(']'):
                    in_string = False
                    in_value = False
                    result.append(char)
                # Otherwise, this might be an unescaped quote WITHIN a value
                elif in_value:
                    # This is likely an unescaped quote within the value
                    print(f"[REPAIR] Found unescaped quote at position {i}, escaping...")
                    result.append('\\')
                    result.append(char)
                else:
                    # Not sure, assume it's the end of string
                    in_string = False
                    result.append(char)
        else:
            result.append(char)
            # Track when we're in a value (after : and inside string)
            if char == ':' and not in_string:
                in_value = True

        i += 1

    return ''.join(result)


def repair_unterminated_strings(json_str):
    """
    Detect and repair unterminated strings in JSON.
    Common issue: string values that span multiple lines without closing quotes.

    Strategy:
    1. Find unterminated strings (quote followed by newline without closing quote)
    2. Close the string at the end of the line (before newline)
    3. Continue looking for the next field
    """
    lines = json_str.split('\n')
    repaired_lines = []
    in_string = False
    escape_next = False

    for line_idx, line in enumerate(lines):
        if not line.strip():
            repaired_lines.append(line)
            continue

        repaired_line = []
        i = 0

        while i < len(line):
            char = line[i]

            # Handle escape sequences
            if escape_next:
                repaired_line.append(char)
                escape_next = False
                i += 1
                continue

            if char == '\\':
                escape_next = True
                repaired_line.append(char)
                i += 1
                continue

            # Track string state
            if char == '"':
                if in_string:
                    in_string = False
                else:
                    in_string = True
                repaired_line.append(char)
            else:
                repaired_line.append(char)

            i += 1

        # If we reach end of line and still in a string, close it
        if in_string and line_idx < len(lines) - 1:
            # Check if next line looks like a new JSON field or continuation
            next_line = lines[line_idx + 1].strip()

            # If next line starts with a quote or looks like a new field, close this string
            if (next_line.startswith('"') or
                next_line.startswith('}') or
                next_line.startswith(']') or
                re.match(r'^\s*"[\w_]+"\s*:', next_line)):

                print(f"[REPAIR] Closing unterminated string at line {line_idx + 1}")
                repaired_line.append('"')
                in_string = False

        repaired_lines.append(''.join(repaired_line))

    return '\n'.join(repaired_lines)


def _repair_json(json_str):
    """Attempt to repair common JSON issues from LLM responses."""
    # Remove code block markers if present
    if json_str.startswith("```json"):
        json_str = json_str[7:]
    if json_str.startswith("```"):
        json_str = json_str[3:]
    if json_str.endswith("```"):
        json_str = json_str[:-3]

    json_str = json_str.strip()

    # Try to parse as-is first
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"[WARN] Initial JSON parsing failed: {e}")

        # PRIORITY: Use JSONDecoder.raw_decode() - this handles most cases
        try:
            from json import JSONDecoder
            decoder = JSONDecoder()
            result, end_idx = decoder.raw_decode(json_str)
            extra_content = json_str[end_idx:].strip()
            if extra_content:
                print(f"[INFO] Extracted valid JSON, ignoring {len(extra_content)} extra chars: '{extra_content[:100]}'")
            else:
                print(f"[INFO] Successfully parsed JSON with JSONDecoder")
            return result
        except json.JSONDecodeError as e2:
            print(f"[WARN] JSONDecoder.raw_decode failed: {e2}")
        except Exception as e2:
            print(f"[WARN] Unexpected error in JSONDecoder: {e2}")

    # Try removing trailing commas
    try:
        fixed = re.sub(r',(\s*[}\]])', r'\1', json_str)
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Try to repair unterminated strings (common error from line breaks)
    try:
        print("[INFO] Attempting to repair unterminated strings...")
        repaired = repair_unterminated_strings(json_str)
        if repaired != json_str:
            print(f"[INFO] String repair made changes, attempting parse...")
            return json.loads(repaired)
    except json.JSONDecodeError as e:
        print(f"[WARN] String repair didn't fix the issue: {e}")
    except Exception as e:
        print(f"[WARN] String repair error: {e}")

    # Try aggressive quote escaping within string values
    try:
        print("[INFO] Attempting aggressive quote escaping...")
        repaired = escape_unescaped_quotes_in_json(json_str)
        if repaired != json_str:
            print(f"[INFO] Quote escaping made changes, attempting parse...")
            return json.loads(repaired)
    except json.JSONDecodeError as e:
        print(f"[WARN] Quote escaping didn't fix the issue: {e}")
    except Exception as e:
        print(f"[WARN] Quote escaping error: {e}")

    # Try to extract JSON by finding balanced braces
    try:
        first_brace = json_str.find('{')
        if first_brace != -1:
            # Count braces to find the matching closing brace
            brace_count = 0
            in_string = False
            escape_next = False

            for i in range(first_brace, len(json_str)):
                char = json_str[i]

                # Handle escape sequences in strings
                if escape_next:
                    escape_next = False
                    continue

                if char == '\\':
                    escape_next = True
                    continue

                # Track whether we're inside a string
                if char == '"' and not in_string:
                    in_string = True
                elif char == '"' and in_string:
                    in_string = False

                # Only count braces outside of strings
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            # Found the matching closing brace
                            extracted = json_str[first_brace:i+1]
                            print(f"[INFO] Extracted JSON using balanced brace counting ({len(extracted)} chars)")
                            return json.loads(extracted)
    except json.JSONDecodeError as e:
        print(f"[WARN] Balanced brace extraction failed: {e}")
    except Exception as e:
        print(f"[WARN] Unexpected error in brace counting: {e}")

    # If all repairs fail, raise the original error
    print(f"[ERROR] All JSON repair attempts failed")
    print(f"[ERROR] First 500 chars: {json_str[:500]}")
    print(f"[ERROR] Last 200 chars: {json_str[-200:]}")
    raise json.JSONDecodeError("Failed to parse JSON after all repair attempts", json_str, 0)


# ==============================
# AUDIO/VIDEO ANALYSIS HELPERS
# ==============================

def analyze_audio_with_visual_context(transcript_text, frames_summaries_text, metadata=None):
    """
    Intelligently analyze audio by considering visual context and metadata.
    Uses the track name from metadata to detect songs vs original speech.
    """

    has_meaningful_speech = False
    transcript_quality = 'unknown'
    likely_sound_source = None
    audio_visual_correlation = {}
    is_song_lyrics = False
    track_name = ''

    # Check metadata for song/sound info
    if metadata:
        track_name = (metadata.get('track', '') or '').strip()
        artist_name = (metadata.get('artist', '') or '').strip()
        is_original_sound = 'original sound' in track_name.lower() if track_name else True

        if track_name and not is_original_sound:
            is_song_lyrics = True
            likely_sound_source = f"song: {track_name}" + (f" by {artist_name}" if artist_name else "")
            print(f"[AUDIO] Detected attached song: {likely_sound_source}")

    if transcript_text and len(transcript_text.strip()) > 20:
        transcript_lower = transcript_text.lower()
        words = transcript_lower.split()
        unique_words = set(words)
        
        # Check for repetitive non-speech patterns
        repetitive_patterns = ['roar', 'ah', 'um', 'oh', 'hmm', 'purr', 'meow', 'woof', 
                              'buzz', 'hiss', 'click', 'tap', 'thud', 'swoosh', 'whoosh']
        
        # If transcript is mostly repetitive sounds
        if len(unique_words) <= 5 and any(pattern in transcript_lower for pattern in repetitive_patterns):
            has_meaningful_speech = False
            transcript_quality = 'ambient_sounds'
            
            # Now correlate with visual content
            frames_lower = frames_summaries_text.lower() if frames_summaries_text else ""
            
            # Visual-audio correlation mapping
            visual_audio_correlations = {
                # Art/Drawing activities
                ('drawing', 'marker', 'pen', 'pencil', 'sketch', 'art', 'illustrat', 'coloring'): 
                    'marker/pen on paper sounds',
                ('paint', 'brush', 'canvas', 'watercolor', 'acrylic'): 
                    'brush strokes and paint sounds',
                
                # Crafting activities
                ('cutting', 'scissor', 'paper', 'craft'): 
                    'cutting/crafting sounds',
                ('sewing', 'fabric', 'thread', 'stitch'): 
                    'sewing machine or fabric sounds',
                
                # Cooking activities
                ('cooking', 'sizzl', 'pan', 'stove', 'fry'): 
                    'cooking/sizzling sounds',
                ('mixing', 'bowl', 'whisk', 'stir'): 
                    'mixing/stirring sounds',
                
                # Beauty/Grooming
                ('makeup', 'brush', 'powder', 'foundation', 'skincare', 'routine'): 
                    'makeup/skincare application sounds',
                ('hair', 'brush', 'style', 'dry'): 
                    'hair styling sounds',
                
                # Packaging/Unboxing
                ('unbox', 'package', 'open', 'tape', 'box'): 
                    'packaging/unwrapping sounds',
                
                # Nature/Outdoor
                ('nature', 'outdoor', 'tree', 'wind'): 
                    'natural ambient sounds',
                
                # Cleaning/Organizing
                ('cleaning', 'organizing', 'folding', 'tidy'): 
                    'cleaning/organizing sounds'
            }
            
            # Find matching visual-audio correlation
            for visual_keywords, sound_description in visual_audio_correlations.items():
                if any(keyword in frames_lower for keyword in visual_keywords):
                    likely_sound_source = sound_description
                    audio_visual_correlation = {
                        'detected_activity': visual_keywords[0],
                        'likely_sound': sound_description,
                        'confidence': 'high'
                    }
                    break
            
            # If no specific match, make a general inference
            if not likely_sound_source:
                if any(word in frames_lower for word in ['process', 'making', 'creating', 'building']):
                    likely_sound_source = 'process/activity sounds'
                    audio_visual_correlation = {
                        'detected_activity': 'general process',
                        'likely_sound': 'activity-related sounds',
                        'confidence': 'medium'
                    }
                else:
                    likely_sound_source = 'ambient sounds'
                    audio_visual_correlation = {
                        'detected_activity': 'unknown',
                        'likely_sound': 'ambient sounds',
                        'confidence': 'low'
                    }
        
        # Check for actual speech patterns
        elif len(unique_words) > 10 and len(words) > 15:
            if is_song_lyrics:
                has_meaningful_speech = False
                transcript_quality = 'song_lyrics'
            elif any(indicator in transcript_lower for indicator in
                   ['he said', 'she said', 'they said', 'pov:', 'when you', 'that moment']):
                has_meaningful_speech = True
                transcript_quality = 'viral_audio_possible'
            else:
                has_meaningful_speech = True
                transcript_quality = 'original_speech'
        else:
            if is_song_lyrics:
                has_meaningful_speech = False
                transcript_quality = 'song_lyrics'
            else:
                has_meaningful_speech = True
                transcript_quality = 'brief_speech'
    else:
        has_meaningful_speech = False
        transcript_quality = 'no_audio_detected'
        
        # Check what visual activity might produce sounds
        if frames_summaries_text:
            frames_lower = frames_summaries_text.lower()
            if any(word in frames_lower for word in ['drawing', 'writing', 'sketching', 'painting', 'coloring']):
                likely_sound_source = 'visual activity sounds (drawing/writing)'
            elif any(word in frames_lower for word in ['cooking', 'mixing', 'preparing']):
                likely_sound_source = 'cooking/preparation sounds'
            elif any(word in frames_lower for word in ['unboxing', 'opening', 'revealing']):
                likely_sound_source = 'packaging/unboxing sounds'
            elif any(word in frames_lower for word in ['skincare', 'makeup', 'routine']):
                likely_sound_source = 'beauty routine sounds'
    
    audio_type = 'song_lyrics' if is_song_lyrics else ('original_speech' if has_meaningful_speech else 'visual_only')

    return {
        'has_meaningful_speech': has_meaningful_speech,
        'transcript_quality': transcript_quality,
        'likely_sound_source': likely_sound_source,
        'audio_visual_correlation': audio_visual_correlation,
        'transcript_text': transcript_text if has_meaningful_speech else None,
        'audio_description': likely_sound_source or ('no speech detected — visual content only' if transcript_quality == 'no_audio_detected' else transcript_quality),
        'type': audio_type,
        'is_song_lyrics': is_song_lyrics,
        'track_name': track_name,
        'viral_audio_check': transcript_quality == 'viral_audio_possible'
    }


def enhanced_extract_audio_and_frames(tiktok_url, strategy, frames_per_minute, cap, scene_threshold):
    """Enhanced extraction with validation and fallback. Downloads video once."""
    try:
        print(f"[INFO] Starting enhanced extraction for {tiktok_url}")

        # Download video ONCE, then extract
        from processing import download_video as _dl
        video_path = _dl(tiktok_url)

        audio_path, frames_dir, frame_paths = extract_audio_and_frames_from_file(
            video_path, strategy, frames_per_minute, cap, scene_threshold
        )

        # If smart strategy yields too few frames, retry uniform on SAME file
        if strategy == 'smart' and len(frame_paths) < 5:
            print(f"[WARNING] Smart extraction only got {len(frame_paths)} frames, falling back to uniform")

            try:
                _, frames_dir, frame_paths = extract_audio_and_frames_from_file(
                    video_path,
                    strategy='uniform',
                    frames_per_minute=30,
                    cap=60,
                    scene_threshold=scene_threshold
                )

            except Exception as e:
                print(f"[ERROR] Fallback extraction failed: {e}")
                if len(frame_paths) == 0:
                    raise ValueError("No frames could be extracted")

        # Validate audio
        if not audio_path or not os.path.exists(audio_path):
            print("[WARNING] Audio extraction failed, continuing without audio")
            audio_path = None
        else:
            audio_size = os.path.getsize(audio_path)
            if audio_size < 1024:
                print(f"[WARNING] Audio file too small ({audio_size} bytes)")

        # Validate frames
        valid_frames = []
        for fp in frame_paths:
            if os.path.exists(fp) and os.path.getsize(fp) > 1024:
                valid_frames.append(fp)
            else:
                print(f"[WARNING] Frame file invalid: {fp}")

        if len(valid_frames) == 0:
            raise ValueError("No valid frame files found")

        print(f"[SUCCESS] Extraction complete: audio={'yes' if audio_path else 'no'} + {len(valid_frames)} frames")
        return audio_path, frames_dir, valid_frames, video_path

    except Exception as e:
        print(f"[ERROR] Enhanced extraction failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def enhanced_transcribe_audio_with_context(audio_path, frames_summaries_text, metadata=None):
    """Enhanced transcription that considers visual context and metadata for better interpretation."""
    try:
        # Get basic transcription first
        transcript = transcribe_audio(audio_path)

        # Analyze with visual context + metadata track info
        audio_analysis = analyze_audio_with_visual_context(transcript, frames_summaries_text, metadata=metadata)
        
        # Build comprehensive result
        if audio_analysis.get('is_song_lyrics'):
            track = audio_analysis.get('track_name', 'Unknown')
            return {
                'transcript': transcript if transcript else "",
                'quality': 'song_lyrics',
                'quality_reason': f"Attached song detected: {track}. Transcript contains song lyrics, not creator speech.",
                'is_reliable': False,
                'is_song_lyrics': True,
                'track_name': track,
                'audio_context': audio_analysis,
                'sound_interpretation': audio_analysis['likely_sound_source']
            }
        elif audio_analysis['has_meaningful_speech']:
            return {
                'transcript': transcript,
                'quality': 'good',
                'quality_reason': f"Clear speech detected ({audio_analysis['transcript_quality']})",
                'is_reliable': True,
                'audio_context': audio_analysis
            }
        else:
            quality_reason = f"Non-speech audio detected: {audio_analysis['likely_sound_source'] or 'ambient sounds'}"

            return {
                'transcript': transcript if transcript else "",
                'quality': audio_analysis['transcript_quality'],
                'quality_reason': quality_reason,
                'is_reliable': False,
                'audio_context': audio_analysis,
                'sound_interpretation': audio_analysis['likely_sound_source']
            }
        
    except Exception as e:
        print(f"[ERROR] Transcription error: {e}")
        return {
            'transcript': f"(Transcription error: {str(e)})",
            'quality': 'error',
            'quality_reason': str(e),
            'is_reliable': False,
            'audio_context': {}
        }


def _strip_transcript_timestamps(transcript_text: str) -> str:
    """Strip timestamp markers and metadata from transcript for user-facing display."""
    import re
    if not transcript_text:
        return ''
    lines = transcript_text.strip().split('\n')
    clean = []
    for line in lines:
        if line.startswith('[SPEECH PACE:') or line.startswith('[PAUSE:') or line.startswith('[TRANSCRIBE]'):
            continue
        stripped = re.sub(r'^\[\d+\.\d+s-\d+\.\d+s\]\s*', '', line).strip()
        if stripped:
            clean.append(stripped)
    return ' '.join(clean)


def analyze_satisfaction_elements(frames_summaries_text):
    """Detect satisfaction elements in visual content"""
    frames_lower = frames_summaries_text.lower() if frames_summaries_text else ""
    
    # Satisfaction patterns
    satisfaction_patterns = {
        'precision_work': ['coloring within lines', 'precise', 'careful', 'detailed', 'accurate'],
        'transformation': ['filling in', 'covering', 'applying', 'completing', 'transforming'],
        'completion': ['finishing', 'completing', 'final', 'done', 'finished'],
        'rhythmic': ['repetitive', 'rhythmic', 'systematic', 'methodical', 'consistent'],
        'sensory': ['smooth', 'satisfying', 'gentle', 'soft', 'texture']
    }
    
    detected_elements = {}
    for category, patterns in satisfaction_patterns.items():
        detected_elements[category] = any(pattern in frames_lower for pattern in patterns)
    
    satisfaction_score = sum(detected_elements.values())
    
    return {
        'satisfaction_elements': detected_elements,
        'satisfaction_score': satisfaction_score,
        'highly_satisfying': satisfaction_score >= 3,
        'primary_satisfaction': max(detected_elements, key=detected_elements.get) if any(detected_elements.values()) else None
    }


CONTENT_TYPE_LABELS = {
    'visual_art_process': 'visual art / drawing process',
    'transformation': 'before-and-after transformation',
    'beauty_routine': 'beauty / skincare routine',
    'cooking_tutorial': 'cooking / recipe tutorial',
    'unboxing': 'unboxing / product reveal',
    'organizing': 'cleaning / organizing',
    'general': 'general content',
}


def _readable_content_type(code):
    """Convert internal content_type codes to human-readable labels."""
    return CONTENT_TYPE_LABELS.get(code, code)


def create_visual_content_description(frames_summaries_text, audio_context=None):
    """Analyze visual content type and satisfaction potential"""
    try:
        frames_lower = frames_summaries_text.lower() if frames_summaries_text else ""
        content_type = 'general'

        # Detect content type using word boundaries to avoid false matches
        import re
        def _has_word(text, words):
            return any(re.search(r'\b' + w, text) for w in words)

        if _has_word(frames_lower, ['drawing', 'artwork', 'sketch', 'illustrat', 'coloring', 'painting a ']):
            content_type = 'visual_art_process'
        elif _has_word(frames_lower, ['transform', 'before and after', 'before vs']):
            content_type = 'transformation'
        elif _has_word(frames_lower, ['skincare', 'makeup', 'beauty routine']):
            content_type = 'beauty_routine'
        elif _has_word(frames_lower, ['cooking', 'recipe', 'baking', 'food prep']):
            content_type = 'cooking_tutorial'
        elif _has_word(frames_lower, ['unbox', 'package', 'reveal', 'opening a ']):
            content_type = 'unboxing'
        elif _has_word(frames_lower, ['cleaning', 'organizing', 'tidying', 'sorting']):
            content_type = 'organizing'
        
        # Get satisfaction analysis
        satisfaction_analysis = analyze_satisfaction_elements(frames_summaries_text)
        
        # Check for visual promise/delivery
        has_promise = any(word in frames_lower for word in ['outline', 'sketch', 'empty', 'before', 'start', 'beginning'])
        has_delivery = any(word in frames_lower for word in ['complete', 'finish', 'done', 'final', 'result', 'after'])
        
        return {
            'description': f"Visual analysis: {frames_summaries_text[:200]}...",
            'content_type': content_type,
            'has_strong_visual_narrative': has_promise and has_delivery,
            'satisfaction_analysis': satisfaction_analysis,
            'visual_promise_delivery': {
                'has_promise': has_promise,
                'has_delivery': has_delivery,
                'narrative_strength': 'strong' if (has_promise and has_delivery) else 'weak'
            }
        }
    except Exception as e:
        print(f"[ERROR] Visual content description failed: {e}")
        return {
            'description': "Visual content analysis",
            'content_type': 'general',
            'has_strong_visual_narrative': False,
            'satisfaction_analysis': {'highly_satisfying': False, 'satisfaction_elements': {}},
            'visual_promise_delivery': {'has_promise': False, 'has_delivery': False}
        }


def generate_timing_breakdown(duration_seconds):
    """
    Generate dynamic timing breakdown based on video duration.
    Returns a formatted string for the prompt.
    """
    try:
        duration = int(duration_seconds)
    except (ValueError, TypeError):
        duration = 30  # Default fallback

    # Generate timing intervals based on video length
    if duration <= 15:
        # Very short videos
        intervals = [
            "0-1s: [Hook and opening]",
            "1-5s: [Core content/reveal]",
            f"5-{duration}s: [Payoff and close]"
        ]
    elif duration <= 30:
        # Short videos (15-30s)
        mid = duration // 2
        end = duration
        intervals = [
            "0-1s: [Hook]",
            "1-3s: [Promise/setup]",
            f"3-{mid}s: [Tension/context building]",
            f"{mid}-{end-3}s: [Building to payoff]",
            f"{end-3}-{end}s: [Payoff and close]"
        ]
    elif duration <= 60:
        # Medium videos (30-60s)
        q1 = duration // 4
        mid = duration // 2
        q3 = (duration * 3) // 4
        end = duration
        intervals = [
            "0-1s: [Hook]",
            "1-3s: [Promise]",
            f"3-{q1}s: [Initial context/stakes]",
            f"{q1}-{mid}s: [Tension building/examples]",
            f"{mid}-{q3}s: [Further development]",
            f"{q3}-{end-3}s: [Final build to payoff]",
            f"{end-3}-{end}s: [Payoff delivery and close]"
        ]
    else:
        # Long videos (60s+)
        q1 = duration // 4
        mid = duration // 2
        q3 = (duration * 3) // 4
        end = duration
        intervals = [
            "0-1s: [Hook]",
            "1-3s: [Promise]",
            f"3-{q1}s: [Context and stakes]",
            f"{q1}-{mid}s: [Tension and examples]",
            f"{mid}-{q3}s: [Secondary loops/development]",
            f"{q3}-{end-5}s: [Building to climax]",
            f"{end-5}-{end}s: [Payoff and resolution]"
        ]

    return "\n".join(intervals)


# ==============================
# PDF GENERATION - SERVER-SIDE WITH PLAYWRIGHT
# ==============================

async def generate_pdf_from_html(html_content, output_path=None):
    """
    Generate PDF from HTML using playwright (headless Chrome).
    Returns PDF bytes if output_path is None, otherwise saves to file.
    """
    from playwright.async_api import async_playwright

    try:
        print("[PDF] Launching headless browser...")
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage']
            )

            page = await browser.new_page()

            await page.set_viewport_size({'width': 1100, 'height': 1600})

            print("[PDF] Loading HTML content...")
            await page.set_content(html_content, wait_until='networkidle', timeout=30000)

            # Prepare page for PDF: expand tabs, hide UI, force-load images
            await page.evaluate("""() => {
                // Show all tab content (supports both old .tab-content and new .tab-pane)
                document.querySelectorAll('.tab-content, .tab-pane').forEach(el => {
                    el.classList.add('active');
                    el.style.display = 'block';
                });

                // Hide UI-only elements
                ['.tab-nav', '.tab-bar', '.results-nav', '.sticky-actions', '#adminLearningSection',
                 '.download-btn-container', '.btn-download-pdf', '.action-bar'
                ].forEach(sel => {
                    document.querySelectorAll(sel).forEach(el => el.style.display = 'none');
                });

                // Remove scroll limits
                document.querySelectorAll('[style*="max-height"]').forEach(el => {
                    el.style.maxHeight = 'none';
                    el.style.overflow = 'visible';
                });
                document.querySelectorAll('[style*="overflow-y"]').forEach(el => {
                    el.style.overflow = 'visible';
                });

                // Force-load all lazy images (critical for frames)
                document.querySelectorAll('img[loading="lazy"]').forEach(img => {
                    img.removeAttribute('loading');
                    if (img.dataset.src) {
                        img.src = img.dataset.src;
                    }
                });
            }""")

            # Wait for images to decode
            await page.evaluate("""() => {
                return Promise.all(
                    Array.from(document.images)
                        .filter(img => !img.complete)
                        .map(img => new Promise(resolve => {
                            img.onload = resolve;
                            img.onerror = resolve;
                            setTimeout(resolve, 3000);
                        }))
                );
            }""")

            await asyncio.sleep(1)

            print("[PDF] Generating PDF...")
            pdf_options = {
                'format': 'A4',
                'print_background': True,
                'scale': 0.72,
                'margin': {
                    'top': '12mm',
                    'right': '12mm',
                    'bottom': '12mm',
                    'left': '12mm'
                }
            }

            if output_path:
                pdf_options['path'] = output_path
                await page.pdf(**pdf_options)
                print(f"[PDF] Saved to {output_path}")
                await browser.close()
                print("[PDF] Browser closed")
                return output_path
            else:
                pdf_bytes = await page.pdf(**pdf_options)
                print(f"[PDF] Generated {len(pdf_bytes)} bytes")
                await browser.close()
                print("[PDF] Browser closed")
                return pdf_bytes

    except Exception as e:
        print(f"[PDF ERROR] Failed to generate PDF: {e}")
        raise


def generate_pdf_sync(html_content, output_path=None):
    """Synchronous wrapper for async PDF generation"""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(generate_pdf_from_html(html_content, output_path))
        loop.close()
        return result
    except Exception as e:
        print(f"[PDF ERROR] Sync wrapper failed: {e}")
        raise


# ==============================
# MAIN ANALYSIS FUNCTION - COMPREHENSIVE & ADAPTIVE
# ==============================

def _build_format_match_section(match):
    """Build format match comparison section for GPT prompt."""
    if not match:
        return ""

    ref_scores = match.get('scores', {})
    scores_str = ', '.join(f"{k}: {v}/10" for k, v in ref_scores.items()) if ref_scores else 'N/A'

    ref_what = match.get('what_this_video_is', 'N/A')
    ref_why = match.get('why_it_performed', 'N/A')

    return f"""
=== FORMAT MATCH DETECTED ===
A previously analyzed video uses a VERY SIMILAR FORMAT to this one.
IMPORTANT: The reference below is a DIFFERENT video. Any mention of "the creator's note" in the
reference data refers to THAT video's creator, NOT the current video's creator. Do NOT attribute
the reference video's creator note, context, or stated goals to the current video.
Only use the current video's "Creator's note" field (above) for creator-provided context.

REFERENCE VIDEO (Analysis #{match['analysis_id']}):
- Title: {match['video_title']}
- Views: {match.get('view_count', 'unknown')}
- Format: {match['fingerprint'].get('format_summary', 'N/A')}
- Scores: {scores_str}
- What that video was: {ref_what}
- Why that video performed the way it did: {ref_why}

INSTRUCTIONS FOR FORMAT MATCH:
You MUST include a ===FORMAT_MATCH=== section in your response that:
1. Acknowledges this video uses a similar format to the reference video
2. Compares execution quality — what did the reference do better/differently?
3. Identifies specific moments where this video diverges from the successful version
4. Gives actionable advice based on what worked in the reference video
5. Notes whether the performance gap is due to execution, audience, timing, or niche differences

Do NOT just say "similar format" — point out SPECIFIC execution differences.
If the reference had higher views, explain exactly what it did better.
If THIS video outperforms the reference, explain what improvements it made.
Do NOT reference the other video's creator note as if it applies to this video.
"""


def _build_comment_section(comment_insights):
    """Build comment analysis section for GPT prompt"""
    if not comment_insights or not comment_insights.get('total_comments'):
        return ""

    total = comment_insights.get('total_comments', 0)
    categorization = comment_insights.get('categorization', {})
    consensus = comment_insights.get('consensus_patterns', [])
    ai_insights = comment_insights.get('ai_insights', '')

    section = f"""
VIEWER COMMENT ANALYSIS ({total} comments analyzed):

ENGAGEMENT TYPE BREAKDOWN:
- Substantive comments: {categorization.get('percentages', {}).get('substantive', 0)}% (viewers articulating specific moments)
- Emoji-only reactions: {categorization.get('percentages', {}).get('emoji_only', 0)}% (emotional but non-verbal)
- Generic reactions: {categorization.get('percentages', {}).get('generic', 0)}%
→ {categorization.get('insight', '')}

CONSENSUS PATTERNS (what viewers collectively agreed on - ranked by total likes):
"""

    if consensus:
        for i, pattern in enumerate(consensus[:5], 1):
            section += f"\n{i}. {pattern['theme']} - {pattern['total_likes']} total likes across {pattern['mentions']} comments"
            if pattern.get('examples'):
                section += f"\n   Example: \"{pattern['examples'][0]['text']}\" ({pattern['examples'][0]['likes']} likes)"
    else:
        section += "\nNo strong consensus patterns detected."

    section += f"""

VIEWER INSIGHTS (what comments reveal):
{ai_insights}

CRITICAL ANALYSIS REQUIREMENTS FOR COMMENTS:
1. WHY PEOPLE WATCHED: What do comments reveal drew them in? (intended hook or accidental element?)
2. WHAT INTRIGUED THEM: What created curiosity? What kept them engaged?
3. WHAT IRRITATED THEM: Did anything frustrate viewers? (Note: irritation can drive engagement)
4. QUESTIONS ASKED:
   - Unanswered curiosity gaps (video opened question but didn't close it)
   - Content ideas for future videos
   - Confusion that needs clarity

Use these insights to identify:
- Gap between INTENT (what video tried to do) vs REALITY (what actually engaged viewers)
- Hidden hooks (unintentional elements that drove more engagement than main content)
- Specific moments that resonated (timestamp mentions, quoted phrases)
- Opportunities to replicate what worked or close gaps that frustrated viewers
"""

    return section


FORMAT_SIMILARITY_MAP = {
    'hook_type': {
        frozenset({'direct_address', 'controversy'}): 0.5,
        frozenset({'curiosity_gap', 'list_tease'}): 0.5,
        frozenset({'text_reveal', 'shocking_stat'}): 0.5,
        frozenset({'transformation_tease', 'process_start'}): 0.5,
        frozenset({'question', 'curiosity_gap'}): 0.5,
        frozenset({'relatable_scenario', 'direct_address'}): 0.3,
    },
    'structure': {
        frozenset({'hook_list_cta', 'hook_buildup_reveal'}): 0.5,
        frozenset({'hook_problem_solution', 'hook_tutorial_steps'}): 0.5,
        frozenset({'hook_story_lesson', 'hook_buildup_reveal'}): 0.5,
        frozenset({'hook_demo_proof', 'hook_process_result'}): 0.5,
        frozenset({'hook_compare_verdict', 'hook_list_cta'}): 0.3,
    },
    'pacing': {
        frozenset({'fast_cuts', 'rapid_fire'}): 0.5,
        frozenset({'slow_reveal', 'steady_build'}): 0.5,
        frozenset({'steady_build', 'dramatic_pause'}): 0.3,
    },
    'content_format': {
        frozenset({'talking_head', 'mixed_format'}): 0.5,
        frozenset({'process_video', 'before_after'}): 0.5,
        frozenset({'talking_head', 'storytime'}): 0.3,
        frozenset({'screen_recording', 'mixed_format'}): 0.3,
        frozenset({'product_showcase', 'before_after'}): 0.3,
    },
    'payoff_type': {
        frozenset({'information_delivery', 'list_completion'}): 0.5,
        frozenset({'transformation_reveal', 'demonstration_result'}): 0.5,
        frozenset({'emotional_punch', 'satisfaction_loop'}): 0.3,
        frozenset({'call_to_action', 'information_delivery'}): 0.3,
    },
    'text_strategy': {
        frozenset({'bold_statements', 'caption_heavy'}): 0.3,
        frozenset({'step_labels', 'caption_heavy'}): 0.3,
        frozenset({'minimal_text', 'none'}): 0.5,
        frozenset({'conversation_style', 'minimal_text'}): 0.3,
    },
    'audio_approach': {
        frozenset({'original_voiceover', 'mixed_voice_and_music'}): 0.5,
        frozenset({'trending_sound', 'song_with_text'}): 0.3,
    },
}


def _fingerprint_key_score(key, val_a, val_b):
    """Score a single fingerprint key: 1.0 for exact match, partial for related values, 0 otherwise."""
    if not val_a or not val_b:
        return 0.0
    a, b = val_a.lower(), val_b.lower()
    if a == b:
        return 1.0
    related = FORMAT_SIMILARITY_MAP.get(key, {})
    pair = frozenset({a, b})
    return related.get(pair, 0.0)


def _describe_match(current_fp, matched_fp, matched_keys_detail):
    """Build a human-readable similarity description from matched fingerprint keys."""
    friendly = {
        'hook_type': {
            'text_reveal': 'text reveal hook', 'question': 'question hook',
            'controversy': 'controversy hook', 'transformation_tease': 'transformation tease',
            'process_start': 'process opening', 'shocking_stat': 'shocking stat hook',
            'relatable_scenario': 'relatable scenario', 'curiosity_gap': 'curiosity gap',
            'list_tease': 'list tease', 'direct_address': 'direct address hook',
        },
        'structure': {
            'hook_buildup_reveal': 'buildup-to-reveal', 'hook_list_cta': 'list with CTA',
            'hook_process_result': 'process-to-result', 'hook_story_lesson': 'story-to-lesson',
            'hook_compare_verdict': 'compare-and-verdict', 'hook_demo_proof': 'demo-and-proof',
            'hook_problem_solution': 'problem-solution', 'hook_tutorial_steps': 'tutorial steps',
        },
        'pacing': {
            'fast_cuts': 'fast cuts', 'slow_reveal': 'slow reveal', 'steady_build': 'steady build',
            'rapid_fire': 'rapid-fire pacing', 'dramatic_pause': 'dramatic pauses',
        },
        'text_strategy': {
            'bold_statements': 'bold text statements', 'step_labels': 'step labels',
            'minimal_text': 'minimal text', 'conversation_style': 'conversational text',
            'caption_heavy': 'heavy captions', 'none': 'no text overlay',
        },
        'audio_approach': {
            'original_voiceover': 'original voiceover', 'trending_sound': 'trending sound',
            'original_sound_no_speech': 'original sound (no speech)',
            'song_with_text': 'song with text', 'mixed_voice_and_music': 'voice and music mix',
        },
        'content_format': {
            'talking_head': 'talking head', 'process_video': 'process video',
            'before_after': 'before/after', 'screen_recording': 'screen recording',
            'lifestyle_clip': 'lifestyle clip', 'text_on_screen': 'text on screen',
            'mixed_format': 'mixed format', 'product_showcase': 'product showcase',
            'storytime': 'storytime', 'skit': 'skit',
        },
        'payoff_type': {
            'transformation_reveal': 'transformation reveal', 'information_delivery': 'information delivery',
            'emotional_punch': 'emotional punch', 'demonstration_result': 'demonstration result',
            'list_completion': 'list completion', 'cliffhanger': 'cliffhanger',
            'call_to_action': 'call to action', 'satisfaction_loop': 'satisfaction loop',
        },
    }
    def _friendly_val(key, val):
        return friendly.get(key, {}).get(val, val.replace('_', ' '))

    exact = [k for k, s in matched_keys_detail if s == 1.0]
    partial = [k for k, s in matched_keys_detail if 0 < s < 1.0]
    parts = []
    if exact:
        descriptions = [_friendly_val(k, current_fp.get(k, '?')) for k in exact]
        parts.append(f"Both use {', '.join(descriptions)}")
    if partial:
        descriptions = [f"{_friendly_val(k, current_fp.get(k, '?'))} (vs. {_friendly_val(k, matched_fp.get(k, '?'))})" for k in partial]
        parts.append(f"Similar approach: {', '.join(descriptions)}")
    return '. '.join(parts) if parts else 'Similar format'


def find_format_matches(current_fingerprint, user_id=None, exclude_analysis_id=None):
    """Find previously analyzed videos with similar format fingerprints using fuzzy matching."""
    if not current_fingerprint:
        return None

    from models import Analysis
    query = Analysis.query.filter(
        Analysis.format_fingerprint.isnot(None),
        Analysis.status == 'completed'
    )
    if exclude_analysis_id:
        query = query.filter(Analysis.id != exclude_analysis_id)

    candidates = query.order_by(Analysis.created_at.desc()).limit(100).all()
    if not candidates:
        return None

    compare_keys = ['hook_type', 'structure', 'pacing', 'text_strategy',
                    'audio_approach', 'content_format', 'payoff_type']

    best_match = None
    best_score = 0
    best_detail = []

    for analysis in candidates:
        fp = analysis.format_fingerprint
        if not fp or not isinstance(fp, dict):
            continue

        key_scores = []
        for k in compare_keys:
            s = _fingerprint_key_score(k, current_fingerprint.get(k), fp.get(k))
            key_scores.append((k, s))
        score = sum(s for _, s in key_scores) / len(compare_keys)

        if score > best_score and score >= 0.5:
            best_score = score
            best_detail = key_scores
            data = analysis.analysis_data or {}
            best_match = {
                'analysis_id': analysis.id,
                'video_url': analysis.video_url,
                'video_title': analysis.video_title or 'Untitled',
                'score': round(score, 2),
                'matched_keys': sum(1 for _, s in key_scores if s > 0),
                'key_scores': key_scores,
                'fingerprint': fp,
                'view_count': data.get('view_count', data.get('actual_view_count', '')),
                'what_this_video_is': (data.get('what_this_video_is') or '')[:500],
                'why_it_performed': (data.get('why_it_performed') or '')[:500],
                'improvements': (data.get('improvements') or '')[:300],
                'scores': data.get('scores', {}),
            }

    if best_match:
        best_match['similarity_description'] = _describe_match(
            current_fingerprint, best_match['fingerprint'], best_detail)
        print(f"[FORMAT MATCH] Found match: Analysis #{best_match['analysis_id']} "
              f"({best_match['video_title']}) — score={best_match['score']}, "
              f"keys: {[(k, round(s, 1)) for k, s in best_detail if s > 0]}")
    return best_match


def store_hook_intelligence(analysis_id, gpt_result, metadata=None):
    """Store classified hook mechanisms after analysis completes."""
    hook_mechs = gpt_result.get('hook_mechanisms', {})
    if not hook_mechs or not hook_mechs.get('hooks'):
        return None

    fp = gpt_result.get('format_fingerprint', {})
    content_type = gpt_result.get('content_type', '')

    # Parse view count to integer
    view_raw = 0
    vc = gpt_result.get('view_count', '')
    if metadata:
        view_raw = metadata.get('view_count', 0) or 0
    if not view_raw and vc:
        try:
            clean = str(vc).lower().replace(',', '').replace(' views', '').strip()
            if 'm' in clean:
                view_raw = int(float(clean.replace('m', '')) * 1_000_000)
            elif 'k' in clean:
                view_raw = int(float(clean.replace('k', '')) * 1_000)
            else:
                view_raw = int(float(clean))
        except (ValueError, TypeError):
            pass

    eng_rate = 0.0
    comment_count = 0
    if metadata:
        eng_metrics = metadata.get('engagement_metrics', {})
        eng_rate = eng_metrics.get('total_engagement_rate', 0) or 0
        comment_count = metadata.get('comment_count', 0) or 0

    try:
        pattern = HookPattern(
            analysis_id=analysis_id,
            hooks_classified=hook_mechs.get('hooks', []),
            format_hook_fit=hook_mechs.get('format_hook_fit', ''),
            content_format=fp.get('content_format', ''),
            hook_type_category=fp.get('hook_type', ''),
            structure=fp.get('structure', ''),
            content_type=content_type,
            view_count_raw=view_raw,
            performance_level=gpt_result.get('performance_level', ''),
            engagement_rate=eng_rate,
            comment_count=comment_count,
        )
        db.session.add(pattern)
        db.session.commit()
        print(f"[HOOK INTELLIGENCE] Stored {len(hook_mechs.get('hooks', []))} classified hooks "
              f"for analysis #{analysis_id} (format: {fp.get('content_format', 'unknown')})")
        return pattern
    except Exception as e:
        print(f"[HOOK INTELLIGENCE] Error storing: {e}")
        db.session.rollback()
        return None


def store_hook_formulas(analysis_id, gpt_result, metadata=None, video_url=None, video_title=None):
    """Save extracted hook formula templates for cross-analysis accumulation."""
    from models import HookFormula

    all_hooks = gpt_result.get('all_hooks_identified', {})
    replication = gpt_result.get('replication_formula', {})
    fp = gpt_result.get('format_fingerprint', {})
    content_goal = gpt_result.get('content_goal', {})

    view_raw = 0
    if metadata:
        view_raw = metadata.get('view_count', 0) or 0

    formulas_to_save = []

    if all_hooks.get('text_hook_formula'):
        formulas_to_save.append({
            'formula_template': all_hooks['text_hook_formula'],
            'hook_types': ['text'],
            'formula_name': None,
        })

    if all_hooks.get('visual_hook_formula'):
        formulas_to_save.append({
            'formula_template': all_hooks['visual_hook_formula'],
            'hook_types': ['visual'],
            'formula_name': None,
        })

    verbal_formula = all_hooks.get('verbal_hook_formula')
    if verbal_formula:
        hook_types = ['verbal']
        if 'also appears as' in verbal_formula.lower() or 'text hook' in verbal_formula.lower():
            hook_types.append('text')
        formulas_to_save.append({
            'formula_template': verbal_formula,
            'hook_types': hook_types,
            'formula_name': None,
        })

    rep_formula = replication.get('hook_formula')
    if rep_formula and rep_formula.lower() not in ('none', 'visual-only hook', ''):
        rep_clean = rep_formula.split('(')[0].strip().lower()
        already_saved = any(
            rep_clean in f['formula_template'].lower() or
            f['formula_template'].split('(')[0].strip().lower() in rep_clean
            for f in formulas_to_save
        )
        if not already_saved:
            formulas_to_save.append({
                'formula_template': rep_formula,
                'hook_types': ['verbal', 'structural'],
                'formula_name': replication.get('formula_name'),
            })
        else:
            for f in formulas_to_save:
                if not f.get('formula_name'):
                    f['formula_name'] = replication.get('formula_name')
                if 'structural' not in f['hook_types']:
                    f['hook_types'].append('structural')
                break

    if not formulas_to_save:
        print(f"[HOOK FORMULAS] No hook formulas extracted for analysis #{analysis_id}")
        return []

    saved = []
    try:
        # Delete formulas from prior analyses of the same video to avoid duplicates on reanalysis
        if video_url:
            old = HookFormula.query.filter(
                HookFormula.video_url == video_url,
                HookFormula.analysis_id != analysis_id,
            ).all()
            if old:
                for o in old:
                    db.session.delete(o)
                print(f"[HOOK FORMULAS] Removed {len(old)} old formulas for reanalyzed video")

        for f in formulas_to_save:
            record = HookFormula(
                analysis_id=analysis_id,
                formula_template=f['formula_template'],
                formula_name=f.get('formula_name') or replication.get('formula_name', ''),
                hook_types=f['hook_types'],
                format_context=replication.get('hook_format_context', ''),
                video_url=video_url or '',
                video_title=video_title or '',
                content_format=fp.get('content_format', ''),
                goal_type=content_goal.get('goal_type', '') if isinstance(content_goal, dict) else '',
                view_count_raw=view_raw,
                performance_level=gpt_result.get('performance_level', ''),
            )
            db.session.add(record)
            saved.append(record)
        db.session.commit()
        print(f"[HOOK FORMULAS] Saved {len(saved)} hook formulas for analysis #{analysis_id}: "
              + ", ".join(f"{f['hook_types']}" for f in formulas_to_save))
        return saved
    except Exception as e:
        print(f"[HOOK FORMULAS] Error storing: {e}")
        db.session.rollback()
        return []


def retrieve_hook_formulas_for_context(goal_type=None, content_format=None, limit=20):
    """Retrieve accumulated hook formulas for injection into analysis context."""
    from models import HookFormula

    query = HookFormula.query
    if goal_type:
        query = query.filter(
            (HookFormula.goal_type == goal_type) | (HookFormula.goal_type == '')
        )
    formulas = query.order_by(HookFormula.view_count_raw.desc()).limit(limit).all()
    if not formulas:
        return ''

    seen_templates = set()
    unique = []
    for f in formulas:
        normalized = f.formula_template.strip().lower()
        if normalized not in seen_templates:
            seen_templates.add(normalized)
            unique.append(f)

    if not unique:
        return ''

    context = "\n\n=== HOOK FORMULA LIBRARY (from previous analyses) ===\n"
    context += "These are hook TEMPLATES extracted from analyzed videos. They are fill-in-the-blank "
    context += "patterns, not instructions. When suggesting hooks for THIS video, you may reference "
    context += "these as options — but only if they genuinely fit this video's format and goal. "
    context += "A formula that worked for a tutorial may also work for a sales video with adaptation.\n\n"

    for f in unique:
        types_str = ', '.join(f.hook_types) if f.hook_types else 'unknown'
        views_str = f""
        if f.view_count_raw and f.view_count_raw > 0:
            if f.view_count_raw >= 1_000_000:
                views_str = f" ({f.view_count_raw / 1_000_000:.1f}M views)"
            elif f.view_count_raw >= 1_000:
                views_str = f" ({f.view_count_raw / 1_000:.0f}k views)"
        context += f"- [{types_str}] {f.formula_template}"
        if f.formula_name:
            context += f" (from: {f.formula_name})"
        context += f"{views_str}\n"
        if f.format_context:
            context += f"  Context: {f.format_context}\n"

    return context


def retrieve_hook_intelligence(format_fingerprint, content_type=None, exclude_analysis_id=None, limit=5):
    """Retrieve hook patterns from similar video formats for cross-analysis intelligence."""
    if not format_fingerprint:
        return []

    content_format = format_fingerprint.get('content_format', '')
    hook_type = format_fingerprint.get('hook_type', '')
    structure = format_fingerprint.get('structure', '')

    if not content_format:
        return []

    query = HookPattern.query.filter(HookPattern.hooks_classified.isnot(None))
    if exclude_analysis_id:
        query = query.filter(HookPattern.analysis_id != exclude_analysis_id)

    candidates = query.order_by(HookPattern.created_at.desc()).limit(50).all()
    if not candidates:
        return []

    scored = []
    for hp in candidates:
        score = 0
        if hp.content_format and hp.content_format.lower() == content_format.lower():
            score += 3
        if hp.structure and structure and hp.structure.lower() == structure.lower():
            score += 2
        if hp.hook_type_category and hook_type and hp.hook_type_category.lower() == hook_type.lower():
            score += 1
        if hp.content_type and content_type and hp.content_type.lower() == content_type.lower():
            score += 1

        if score >= 3:
            scored.append((score, hp))

    scored.sort(key=lambda x: (-x[0], -(x[1].view_count_raw or 0)))

    results = []
    for score, hp in scored[:limit]:
        analysis = Analysis.query.get(hp.analysis_id)
        results.append({
            'analysis_id': hp.analysis_id,
            'video_title': analysis.video_title if analysis else 'Unknown',
            'content_format': hp.content_format,
            'hooks': hp.hooks_classified,
            'format_hook_fit': hp.format_hook_fit,
            'view_count_raw': hp.view_count_raw,
            'performance_level': hp.performance_level,
            'engagement_rate': hp.engagement_rate,
            'comment_count': hp.comment_count,
            'match_score': score,
        })

    if results:
        print(f"[HOOK INTELLIGENCE] Found {len(results)} matching hook patterns "
              f"for format '{content_format}'")
    return results


def classify_video_performance(metadata, user_id, creator_note='', goal='viral_reach'):
    """Classify video as success/mixed/underperforming by comparing engagement rates to the user's history."""
    result = {
        'classification': 'unknown',
        'reasoning': '',
        'like_rate': None,
        'comment_rate': None,
        'share_rate': None,
        'baseline': {},
        'data_gaps': [],
    }

    view_count_raw = (metadata or {}).get('view_count', 0) or 0
    like_count = (metadata or {}).get('like_count', 0) or 0
    comment_count = (metadata or {}).get('comment_count', 0) or 0
    repost_count = (metadata or {}).get('repost_count', 0) or 0

    if not view_count_raw:
        result['data_gaps'].append('view_count')
        result['classification'] = 'unknown'
        result['reasoning'] = 'View count is missing — cannot reliably classify performance.'
        return result

    like_rate = (like_count / view_count_raw * 100) if view_count_raw else 0
    comment_rate = (comment_count / view_count_raw * 100) if view_count_raw else 0
    share_rate = (repost_count / view_count_raw * 100) if view_count_raw else 0
    result['like_rate'] = round(like_rate, 2)
    result['comment_rate'] = round(comment_rate, 4)
    result['share_rate'] = round(share_rate, 4)

    try:
        completed = Analysis.query.filter_by(user_id=user_id, status='completed').all()
        rates = []
        for a in completed:
            d = a.analysis_data or {}
            v = d.get('view_count', '')
            vc_raw = 0
            if isinstance(v, (int, float)):
                vc_raw = int(v)
            elif isinstance(v, str):
                clean = v.lower().replace(',', '').replace(' views', '').strip()
                try:
                    if 'm' in clean:
                        vc_raw = int(float(clean.replace('m', '')) * 1_000_000)
                    elif 'k' in clean:
                        vc_raw = int(float(clean.replace('k', '')) * 1_000)
                    elif clean:
                        vc_raw = int(float(clean))
                except (ValueError, TypeError):
                    pass
            lc = d.get('like_count', 0) or 0
            if vc_raw and vc_raw > 0 and lc:
                rates.append({
                    'like_rate': lc / vc_raw * 100,
                    'comment_rate': (d.get('comment_count', 0) or 0) / vc_raw * 100,
                    'views': vc_raw,
                })

        if len(rates) >= 2:
            avg_like_rate = sum(r['like_rate'] for r in rates) / len(rates)
            avg_comment_rate = sum(r['comment_rate'] for r in rates) / len(rates)
            avg_views = sum(r['views'] for r in rates) / len(rates)
            result['baseline'] = {
                'avg_like_rate': round(avg_like_rate, 2),
                'avg_comment_rate': round(avg_comment_rate, 4),
                'avg_views': int(avg_views),
                'sample_size': len(rates),
            }
        else:
            result['baseline'] = {}
    except Exception as e:
        print(f"[PERF CLASSIFY] Error querying history: {e}")
        result['baseline'] = {}

    creator_lower = (creator_note or '').lower()
    creator_signals_flop = any(s in creator_lower for s in [
        'flop', 'bomb', 'didn\'t work', 'no sales', 'zero sales',
        'didn\'t sell', 'didn\'t convert', 'boosted', 'tiktok gave',
    ])

    is_sales_goal = goal in ('product_sales', 'sales', 'conversions') or any(
        s in creator_lower for s in ['tiktok shop', 'no sales', 'zero sales', 'didn\'t sell']
    )

    reasons = []
    baseline = result['baseline']

    if baseline:
        avg_lr = baseline['avg_like_rate']
        if like_rate < avg_lr * 0.4:
            reasons.append(f"like rate ({like_rate:.1f}%) is well below your average ({avg_lr:.1f}%)")
        elif like_rate < avg_lr * 0.7:
            reasons.append(f"like rate ({like_rate:.1f}%) is below your average ({avg_lr:.1f}%)")
        elif like_rate >= avg_lr * 1.3:
            reasons.append(f"like rate ({like_rate:.1f}%) is above your average ({avg_lr:.1f}%)")

        avg_v = baseline['avg_views']
        if view_count_raw < avg_v * 0.3:
            reasons.append(f"views ({view_count_raw:,}) are well below your average ({avg_v:,})")
        elif view_count_raw < avg_v * 0.6:
            reasons.append(f"views ({view_count_raw:,}) are below your average ({avg_v:,})")
    else:
        if like_rate < 1.0:
            reasons.append(f"like rate is very low ({like_rate:.1f}%)")
        elif like_rate < 2.0:
            reasons.append(f"like rate is below typical ({like_rate:.1f}%)")

    if creator_signals_flop:
        reasons.append("creator noted poor performance")
    if is_sales_goal and any(s in creator_lower for s in ['no sales', 'zero sales', 'didn\'t sell']):
        reasons.append("sales goal with no reported conversions")

    has_reach_problem = view_count_raw < 2000
    if has_reach_problem:
        reasons.append(f"low reach ({view_count_raw:,} views) — not enough people seeing the video regardless of engagement quality")
    result['has_reach_problem'] = has_reach_problem

    negative_signals = sum(1 for r in reasons if any(w in r for w in ['below', 'low', 'poor', 'no reported']))
    positive_signals = sum(1 for r in reasons if 'above' in r)

    if negative_signals >= 2 or (is_sales_goal and 'no reported' in ' '.join(reasons)):
        result['classification'] = 'underperforming'
    elif has_reach_problem:
        result['classification'] = 'mixed'
    elif negative_signals == 1 and positive_signals == 0:
        result['classification'] = 'mixed'
    elif negative_signals == 0 and (positive_signals > 0 or like_rate >= 2.0):
        result['classification'] = 'success'
    elif like_rate < 1.0 and view_count_raw < 10000:
        result['classification'] = 'underperforming'
    else:
        result['classification'] = 'mixed'

    result['reasoning'] = '; '.join(reasons) if reasons else 'Engagement rates appear typical.'
    print(f"[PERF CLASSIFY] {result['classification']}: {result['reasoning']}")
    return result


def detect_product_sales_goal(metadata, creator_note='', user_goal=None):
    """Auto-detect if a video is selling a product. Returns 'sales_conversions' if detected, else None.
    User's explicit goal always wins."""
    if user_goal and user_goal != 'viral_reach':
        return None

    signals = []
    meta = metadata or {}
    description = (meta.get('description', '') or '').lower()
    title = (meta.get('title', '') or '').lower()
    hashtags = [h.lower() for h in (meta.get('hashtags', []) or [])]
    combined = f"{description} {title} {' '.join(hashtags)} {(creator_note or '').lower()}"

    product_hashtags = ['amazonfinds', 'tiktokshop', 'tiktokmademebuyit',
                        'musthave', 'shopnow', 'linkinbio', 'affiliatelink',
                        'amazonfavorites', 'amazonhaul', 'productreview']
    for tag in hashtags:
        if any(pt in tag for pt in product_hashtags):
            signals.append(f"product hashtag: #{tag}")

    price_patterns = ['$', 'only ', 'just ', 'under ', 'sale', 'discount',
                      'off code', 'promo code', 'coupon']
    for pat in price_patterns:
        if pat in combined:
            signals.append(f"price/deal signal: '{pat}'")
            break

    shop_signals = ['link in bio', 'link in profile', 'tiktok shop', 'shop now',
                    'got it on amazon', 'found on amazon', 'amazon find',
                    'sold out', 'selling fast', "run don't walk", 'run!!']
    for sig in shop_signals:
        if sig in combined:
            signals.append(f"shopping signal: '{sig}'")

    if signals:
        print(f"[GOAL DETECT] Product sales signals found: {signals}")
        return 'sales_conversions'

    return None


def _build_caption_hashtag_section(metadata):
    """Build caption/description and hashtag context for the analysis prompt."""
    if not metadata:
        return ""

    description = (metadata.get('description', '') or '').strip()
    hashtags = metadata.get('hashtags', []) or []
    title = (metadata.get('title', '') or '').strip()

    if not description and not hashtags:
        return ""

    parts = ["CAPTION & HASHTAG DATA (from the posted video — analyze these as selling/engagement tools):"]

    if title:
        parts.append(f"Title: {title}")
    if description:
        parts.append(f"Caption/Description: {description}")
    if hashtags:
        parts.append(f"Hashtags: {' '.join('#' + h if not h.startswith('#') else h for h in hashtags)}")

    parts.append("""
Analyze these as STRATEGIC CHOICES, not just metadata:
- Does the caption function as sales copy (benefit-first, price mention, CTA)?
- Do hashtags signal a shopping audience (#amazonfinds, #tiktokshop, #tiktokmademebuyit)?
- Is there a direct CTA ("link in bio", "shop now", "tap the tag")?
- Does the caption complement or contradict the video's hook strategy?
- For product videos: does the caption stack proof (price, authority, urgency)?""")

    return "\n".join(parts)


def retrieve_successful_references(user_id, goal=None, content_type=None, exclude_analysis_id=None, limit=3):
    """Find successful analyses from the user's library for 'what to try instead' suggestions."""
    try:
        query = Analysis.query.filter_by(user_id=user_id, status='completed')
        if exclude_analysis_id:
            query = query.filter(Analysis.id != exclude_analysis_id)
        candidates = query.order_by(Analysis.created_at.desc()).limit(100).all()
    except Exception as e:
        print(f"[SUCCESS REF] Error querying: {e}")
        return []

    scored = []
    for a in candidates:
        d = a.analysis_data or {}
        vc_raw = 0
        v = d.get('view_count', '')
        if isinstance(v, (int, float)):
            vc_raw = int(v)
        elif isinstance(v, str):
            clean = v.lower().replace(',', '').replace(' views', '').strip()
            try:
                if 'm' in clean:
                    vc_raw = int(float(clean.replace('m', '')) * 1_000_000)
                elif 'k' in clean:
                    vc_raw = int(float(clean.replace('k', '')) * 1_000)
                elif clean:
                    vc_raw = int(float(clean))
            except (ValueError, TypeError):
                pass

        lc = d.get('like_count', 0) or 0
        if not vc_raw or vc_raw == 0:
            continue
        like_rate = lc / vc_raw * 100
        if like_rate < 2.0 and vc_raw < 50000:
            continue

        score = 0
        score += min(like_rate, 10)
        if vc_raw >= 100000:
            score += 3
        elif vc_raw >= 50000:
            score += 2
        elif vc_raw >= 20000:
            score += 1

        if goal and d.get('goal') == goal:
            score += 2

        a_ct = d.get('content_type', '') or ''
        if content_type and a_ct and content_type.lower() in a_ct.lower():
            score += 2

        fp = d.get('format_fingerprint', {})
        scored.append({
            'analysis_id': a.id,
            'video_title': a.video_title or 'Untitled',
            'video_url': a.video_url,
            'view_count': v,
            'like_rate': round(like_rate, 1),
            'goal': d.get('goal', ''),
            'format_fingerprint': fp,
            'what_this_video_is': (d.get('what_this_video_is') or '')[:300],
            'replication_formula': d.get('replication_formula', {}),
            'scores': d.get('scores', {}),
            'score': score,
        })

    scored.sort(key=lambda x: -x['score'])
    results = scored[:limit]
    if results:
        print(f"[SUCCESS REF] Found {len(results)} successful references "
              f"(top: #{results[0]['analysis_id']} score={results[0]['score']:.1f})")
    return results


def run_main_analysis(transcript_text, frames_summaries_text, creator_note, platform, target_duration, goal, tone, audience, knowledge_context, view_count=None, performance_level='unknown', metadata=None, audio_insights=None, analysis_depth='standard', comment_insights=None, format_match_context=None, performance_classification=None, successful_references=None, analysis_model='sonnet'):
    """Comprehensive analysis that adapts to ALL video types with deep insights"""
    
    # First analyze frames to understand visual content
    visual_content_analysis = create_visual_content_description(frames_summaries_text)
    
    # Then analyze audio with visual context + metadata track info
    audio_analysis = analyze_audio_with_visual_context(transcript_text, frames_summaries_text, metadata=metadata)

    # Use audio analysis results
    has_speech = audio_analysis['has_meaningful_speech']
    audio_type_info = audio_analysis
    
    # USE PASSED-IN VIEW COUNT (don't re-parse from creator_note unless not provided)
    if not view_count and creator_note:
        # Only parse from creator_note if view_count wasn't provided
        note_lower = creator_note.lower().replace(',', '').strip()
        view_patterns = re.findall(r'(\d+\.?\d*)\s*(k|thousand|m|million|views)?', note_lower)
        if view_patterns:
            for pattern in view_patterns:
                try:
                    num = float(pattern[0])
                    unit = pattern[1] if len(pattern) > 1 else ''
                    if unit in ['k', 'thousand']:
                        view_count = f"{num}k"
                        performance_level = 'good' if num >= 500 else 'moderate' if num >= 100 else 'low'
                        break
                    elif unit in ['m', 'million']:
                        view_count = f"{num}M"
                        performance_level = 'viral'
                        break
                    elif num >= 1000000:
                        view_count = f"{num/1000000:.1f}M"
                        performance_level = 'viral'
                        break
                    elif num >= 1000:
                        view_count = f"{num/1000:.0f}k"
                        performance_level = 'good' if num >= 500000 else 'moderate' if num >= 100000 else 'low'
                        break
                except ValueError:
                    continue
    
    # Build knowledge section
    knowledge_section = ""
    if knowledge_context and len(knowledge_context.strip()) > 100:
        knowledge_section = f"""
KNOWLEDGE BASE CONTEXT:
{knowledge_context}

ANALYSIS APPROACH — OBSERVE FIRST, THEN EVALUATE:

STEP 1 — IDENTIFY THE FORMAT:
Before evaluating anything, determine what this video IS. Does it match a known format from the
knowledge base (e.g. Before & After, Expert Callout, List Tease, Process Reveal)? If so, name it.
If it doesn't fit any known format cleanly, describe its structure on its own terms — but only
call it a genuinely new format if it represents a distinct, reusable pattern. Most videos are
variations of existing formats, not new ones.

STEP 2 — INFER THE VIDEO'S LIKELY GOAL(S):
Based on the content, CTA, structure, and audience — what is THIS video trying to achieve?
Possible goals: views/reach, follower growth, sales/inquiries, engagement/comments, authority
building, community, education. A video can serve multiple goals, or clearly prioritize one.
IMPORTANT: Infer the goal from the VIDEO ITSELF — its content, CTA, format, and audience signals.
Do NOT default to "follower growth" or "educational value + authority positioning" unless the
video genuinely demonstrates those intents. Many videos are purely entertainment, satisfying
curiosity, showcasing a process, or selling a product. State what you actually see.

STEP 3 — EVALUATE EXECUTION:
Now grade how well this video executes its own format and serves its own goal(s). Where does it
excel? Where does it fall short? Judge it by its own standards, not by a generic viral checklist.

ANALYSIS REQUIREMENTS:
1. EXPLAIN THE PSYCHOLOGY: How do the hooks grab attention? What curiosity gap is created and
   what questions form in the viewer's mind? When is the gap closed — and does the video end
   there or open a new loop? Trace the flow: hook → promise → tension → payoff.
2. REFERENCE PATTERNS ONLY WHEN RELEVANT: If a knowledge base pattern genuinely matches what
   this video does, cite it. If none fit, say so — do not stretch a pattern to fit.
3. BE SPECIFIC: Analyze EXACTLY what happens in THIS video, not generic observations.
4. DISTINGUISH CONTENT: Differentiate what's spoken vs shown vs written on screen. Compare
   transcript with text overlays to determine if text is captions or added text.
5. PERFORMANCE REASONING: Explain WHY this got {view_count if view_count else 'its current'}
   views given its format, niche, and inferred goal(s).
6. ACTIONABLE IMPROVEMENTS: Suggest changes specific to this video's format and goal — not
   generic advice that applies to every video.
7. TIMING PRECISION: Note pacing, lulls, and where attention may drop.
8. HANDLE ALL VIDEO TYPES: Visual-only, speech, viral audio, tutorials, transformations, etc.
9. CREATOR NOTES: If notes contain questions or context, address them directly.
"""

    # Adapt prompt based on video type
    video_type_context = ""
    is_song = audio_type_info.get('is_song_lyrics', False)
    if is_song:
        song_name = audio_type_info.get('track_name', 'an attached song')
        video_type_context = f"""
This video uses an ATTACHED SONG ("{song_name}") — NOT the creator speaking.
CRITICAL: The transcript below contains SONG LYRICS, not the creator's words. Do NOT:
- Treat the lyrics as the creator's message or voice
- Assume the song's lyrics relate to the video's topic or meaning
- Cite lyrics as "what the creator said"
The song is background audio chosen for mood/trend, not for its lyrical content.
Focus analysis on:
- Visual hooks and on-screen text (the creator's ACTUAL message)
- Why this sound was chosen (trending, mood, pacing)
- How the audio rhythm complements the visual pacing
- Visual satisfaction elements: {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_elements', {})}
"""
    elif not has_speech:
        video_type_context = f"""
This is a VISUAL-ONLY or AMBIENT AUDIO video with {audio_type_info.get('likely_sound_source', 'ambient sounds')}.
Focus analysis on:
- Visual hooks and progression
- EXACT On-screen text vs auto-captions
- Visual satisfaction elements: {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_elements', {})}
- Promise/delivery structure: {visual_content_analysis.get('visual_promise_delivery', {})}
- How {audio_type_info.get('likely_sound_source', 'ambient audio')} enhances the visual experience
"""
    else:
        video_type_context = """
This video has VERBAL CONTENT. Analyze:
- How verbal (from transcript) and visual elements work together
- Whether on-screen text reinforces or adds to spoken content
- The relationship between what's said and what's shown
- Speech delivery effectiveness and clarity
- ensure to compare transcript with text on screen to determine if its added text or captions. if transcript does not match up with text on screen, it is likely added text. if they match up, it is captions.
"""

    # Set up performance classification variables for prompt conditionals
    perf_class = performance_classification or {}
    perf_classification = perf_class.get('classification', 'unknown')

    # Build the performance message separately to avoid f-string issues
    if performance_level == 'draft':
        performance_message = "This is an UNPUBLISHED DRAFT video. Analyze its structure, hooks, retention design, and give specific pre-publish improvement suggestions."
    elif performance_level == 'viral':
        performance_message = f"This video went VIRAL with {view_count} - analyze WHY it succeeded."
    elif perf_classification == 'underperforming':
        performance_message = f"This video got {view_count if view_count else 'limited views'} and UNDERPERFORMED. Diagnose what went wrong — do not treat this as a success."
    else:
        performance_message = f"This video got {view_count if view_count else 'certain performance'} - analyze what's working and what needs to improve to achieve higher success in relation to the chosen goal."

    # Build engagement context from metadata
    engagement_context = ""
    if metadata:
        likes = metadata.get('like_count', 0)
        comments = metadata.get('comment_count', 0)
        reposts = metadata.get('repost_count', 0)
        saves = metadata.get('save_count', 0)
        eng_metrics = metadata.get('engagement_metrics', {})
        eng_rate = eng_metrics.get('total_engagement_rate', 0)
        save_rate = eng_metrics.get('save_rate', 0)
        if likes or comments or reposts:
            engagement_context = f"""
ACTUAL ENGAGEMENT DATA (auto-detected from the platform — use these exact numbers, do NOT fabricate different ones):
- Likes: {likes:,}
- Comments: {comments:,}
- Reposts/Shares: {reposts:,}
- Saves/Bookmarks: {saves:,}{f" (save rate: {save_rate}%)" if save_rate else ""}
- Total engagement rate: {eng_rate}%
NOTE: High saves relative to likes often signals purchase intent or "I need this later" behavior — especially relevant for product videos.
IMPORTANT: Do NOT predict or fabricate follow counts, sales numbers, or engagement
numbers that differ from the data above. You do not have access to follower conversion
data. When discussing engagement in Performance Prediction, reference these ACTUAL
numbers and explain what they reveal about the video's performance."""

    # Build performance classification context
    perf_context = ""
    if perf_class and perf_classification != 'unknown':
        baseline_info = ""
        bl = perf_class.get('baseline', {})
        if bl:
            baseline_info = f" Creator's average like rate: {bl.get('avg_like_rate', '?')}%, average views: {bl.get('avg_views', '?'):,} (based on {bl.get('sample_size', 0)} prior analyses)."
        reach_note = ""
        if perf_class.get('has_reach_problem'):
            reach_note = f"""
REACH PROBLEM: This video has fewer than 2,000 views. Even if engagement quality is good,
not enough people are seeing the video. You MUST address reach in your analysis — explain
why the video isn't getting in front of more people and how to fix that WITHOUT diluting the
video's core goal. Do NOT dismiss low views as "appropriate for the niche." More people
seeing the video is always better."""
        perf_context = f"""
PERFORMANCE CLASSIFICATION: {perf_classification.upper()}
This video's like rate: {perf_class.get('like_rate', '?')}%, comment rate: {perf_class.get('comment_rate', '?')}%.{baseline_info}
Assessment: {perf_class.get('reasoning', '')}
{"Data gaps: " + ", ".join(perf_class.get("data_gaps", [])) if perf_class.get("data_gaps") else ""}
{reach_note}
"""

    # Build successful references context for underperforming videos
    success_ref_context = ""
    if successful_references and perf_classification in ('underperforming', 'mixed'):
        ref_lines = [
            "SUCCESSFUL VIDEOS FROM YOUR LIBRARY (for comparison and 'what to try instead'):",
            "NOTE: These are DIFFERENT videos. Any 'creator's note' references in their summaries",
            "belong to THOSE videos, not the current one. Only the current video's Creator's note applies here.",
        ]
        for ref in successful_references[:3]:
            fp = ref.get('format_fingerprint', {})
            ref_lines.append(
                f"- Analysis #{ref['analysis_id']}: \"{ref['video_title']}\" — {ref['view_count']} views, "
                f"{ref['like_rate']}% like rate, goal: {ref.get('goal', 'unknown')}"
                f"{', format: ' + fp.get('format_summary', '') if fp.get('format_summary') else ''}"
                f"\n  What that video is: {ref.get('what_this_video_is', '')[:200]}"
            )
            rep = ref.get('replication_formula', {})
            if rep.get('formula_name'):
                ref_lines.append(f"  Formula: {rep['formula_name']}")
            if rep.get('invariant'):
                ref_lines.append(f"  Invariant: {rep['invariant'][:150]}")
        success_ref_context = '\n'.join(ref_lines)

    prompt = f"""
You are a video psychology expert analyzing transcribed and extracted data from a {platform} video.
You have been provided with frame-by-frame descriptions and audio transcription below.
You are NOT being asked to view a video directly - you are analyzing the provided text data. {performance_message}

CRITICAL CONTEXT:
- Platform: {platform}
- Performance: {view_count if view_count else 'Not specified'} ({performance_level})
- Creator's note (THIS video only): "{creator_note if creator_note else 'No additional context'}"
  (If reference videos appear below, their creator notes are THEIRS, not this video's. Never attribute another video's creator note to this one.)
- Content type detected: {_readable_content_type(visual_content_analysis.get('content_type', 'general'))}
- Audio type: {audio_type_info.get('audio_description', 'unknown') if audio_type_info.get('audio_description') not in ('no_audio_detected', 'no_audio_stream', 'no audio stream') else 'no speech detected — analyze visuals and on-screen text'}
- Target audience: {audience}
- Duration target: {target_duration}s
- Views: {view_count}
- User's selected goal for replication formula: {goal} (use this ONLY in the replication formula section — do NOT let it influence your analysis of what the video IS or what its actual intent appears to be)
{engagement_context}
{perf_context}

{_build_caption_hashtag_section(metadata) if metadata else ""}

ANTI-FABRICATION RULES:
- Do NOT invent prices, dollar amounts, or product claims unless they appear in the transcript,
  on-screen text, or creator's note. If a sample script needs a claim, use a placeholder like
  [price], [benefit you can honestly claim], or [product name].
- Do NOT invent sales numbers, follower counts, or conversion rates. You have no access to that data.
- Do NOT attribute health claims, ingredients, or benefits to a product unless the video or note
  explicitly states them. "It helps with [X]" is fabrication if the video never said that.
- If the product name is not stated, say "the product" or "[product name]", not a guess.

AUDIO CONTEXT:
{f"SONG LYRICS (attached track: {audio_type_info.get('track_name', 'unknown')}): {transcript_text}  — NOTE: These are song lyrics, NOT the creator speaking. Do not interpret them as the video's message." if is_song else (f"Speech detected: {transcript_text}" if has_speech else f"Non-speech audio: {audio_type_info.get('likely_sound_source', 'ambient sounds')} (based on visual activity)")}

VISUAL CONTENT (frames - what's SHOWN/WRITTEN):
{frames_summaries_text}

VISUAL ANALYSIS:
- Content type: {_readable_content_type(visual_content_analysis.get('content_type', 'general'))}
- Satisfaction score: {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 0)}/5
- Visual narrative: {visual_content_analysis.get('visual_promise_delivery', {}).get('narrative_strength', 'unknown')}

{video_type_context}

{_build_comment_section(comment_insights) if comment_insights else ""}

{knowledge_section}

{_build_format_match_section(format_match_context) if format_match_context else ""}

{success_ref_context}

COMPREHENSIVE ANALYSIS INSTRUCTIONS:
{f"Since this went VIRAL, identify the EXACT psychological triggers and viral mechanics." if performance_level == 'viral' else f"This is an UNPUBLISHED DRAFT — focus on pre-publish improvements: hook strength, retention structure, pacing, visual flow, and what to change BEFORE posting. Be specific and actionable." if performance_level == 'draft' else "Identify opportunities for this specific video that can help improve based on or inspired by proven patterns. Give 2-3 ideas and examples. Instead of saying something like 'enhance visual storytelling' explain to them how they might do that thing and provide strong examples"}


#### DUAL-AXIS PERFORMANCE ASSESSMENT
Every video — including sales, B2B, and service videos — benefits from more people seeing it.
Assess EVERY video on TWO independent axes:

**AXIS 1: REACH EFFICIENCY — Could more people see this?**
Regardless of the video's goal, low views mean fewer people in the funnel. A sales video with
300 views is NOT "performing appropriately for its niche" — it means the hook, format, or
distribution failed to get it in front of enough people. ALWAYS suggest how to widen reach.
- Under 2,000 views: The video is not reaching enough people. Diagnose WHY (weak hook, narrow
  framing, no curiosity gap for non-buyers, algorithm signals) and suggest specific fixes.
- 2,000-10,000 views: Moderate reach. Identify what's limiting it and what could push it further.
- 10,000+ views: Good reach. Focus on whether the RIGHT people are watching.

**AXIS 2: GOAL EFFECTIVENESS — Does it accomplish what it's trying to do?**
Once people watch, does the video achieve its goal?
- For sales: Does it create desire, handle objections, and drive action?
- For services: Does it demonstrate expertise and generate inquiries?
- For entertainment: Does it drive engagement, shares, and follows?
- For education: Does it deliver value and build authority?

**NEVER say a low-view video has "appropriate performance" just because it's in a niche.**
A niche video with 300 views still has a reach problem. It may ALSO have great conversion
quality — say both things. "The sales structure is strong, but fewer than 300 people saw it.
Here's how to get this in front of 10x more people without diluting the conversion intent."

**For sales/service videos specifically:**
You can widen reach WITHOUT losing conversion quality. Common techniques:
- Broaden the hook to catch adjacent audiences while keeping the sales structure intact
- Use a curiosity-gap or story hook that entertains non-buyers but still funnels buyers
- Make the opening universally interesting, then narrow to the target audience mid-video
- Add controversy or debate elements that boost algorithm distribution

**View count context (for scoring, not for dismissing low views):**
- Entertainment: 10K low, 100K moderate, 500K+ good, 1M+ viral
- B2B/Services: 10K solid, 50K excellent, 90K+ outstanding
- E-commerce: 50K good, 200K excellent, 500K+ outstanding
These thresholds tell you HOW WELL it did — but even a "solid" B2B video at 10K views should
get suggestions for reaching 50K. The ceiling is always higher.

**IF A VIDEO IS ABOUT SELLING/SERVICE/PRODUCT:**
Assess BOTH axes independently:
1. REACH: Why did it get this many (or few) views? How to get more eyeballs?
2. CONVERSION: Did it sell effectively? What sales psychology worked or failed?
A video can have great sales structure but terrible reach (strong axis 2, weak axis 1).
A video can have huge views but zero conversions (strong axis 1, weak axis 2).
Diagnose BOTH. Never let one axis excuse the other.


1. FIRST 3 SECONDS BREAKDOWN:
   - Frame by frame: What EXACTLY appears and why was it successful or unsuccessful?
   - What EXACT texts on the screen are shown (from frames, not transcript)? DO NOT MAKE UP TEXT ELEMENTS THAT ARE NOT IN ANY FRAMES.
   - What's the audio (speech from transcript, or {audio_type_info.get('likely_sound_source', 'sounds')})?
   - Is there a visual hooks grab attention? If so, what? Why did it work?
   - Rate the hook strength and explain WHY while educating on how to improve or how to replicate if its already good.

2. PERFORMANCE MECHANICS:
   {f"- What specific elements made this shareable?{chr(10)}   - What psychological triggers drove the viral spread?{chr(10)}   - How did it tap into platform algorithms?{chr(10)}   - What made people watch to completion?" if performance_level == 'viral' else f"- What's preventing viral growth?{chr(10)}   - Which psychological triggers are missing?{chr(10)}   - How could platform algorithms be better leveraged?{chr(10)}   - Where do viewers likely drop off?"}

3. CONTENT STRUCTURE ANALYSIS:
   - Hook mechanisms (0-3s): How does it stop scrolling?
   - Promise delivery (3-10s): What, is anything, is promised or an implied promise? What curiosity gap is created?
   - Retention mechanics (middle): What keeps viewers? What builds tension while they wait for the promise delivery.
   - Payoff (end): How does it close the curiosity gap, satisfy, or create sharing impulse?

4. AUDIO-VISUAL INTEGRATION:
   - How does {audio_type_info.get('audio_description', 'the audio')} enhance the visual content?
   - Are sounds and visuals synchronized effectively?
   - Does the audio-visual combination create satisfaction?

5. ON-SCREEN SELLING SIGNALS (detect even without spoken words):
   Look for visual selling elements that exist OUTSIDE the transcript:
   - TikTok Shop tag/orange basket icon visible in frames
   - Price text overlays ("$5", "under $20") shown on screen
   - "Link in bio" or "Shop now" text overlays
   - Product close-ups, demonstrations, before/after comparisons
   - Screenshot overlays (search results, articles, reviews as proof)
   - Authority text ("dermatologist approved", "Vogue recommended")
   - Comment proof shown on screen ("everyone asking where I got this")
   These signals prove selling intent even when the transcript contains NO sales language.
   Report what you actually see in the frames — do not assume signals that aren't visible.

6. TRANSCRIPT CORRECTION FROM ON-SCREEN TEXT:
   The transcript comes from audio recognition, which can mishear words — especially product
   names, brand names, and technical terms. When on-screen text clearly shows a word that the
   transcript garbled (e.g., screen shows "exfoliating" but transcript says "exfolia"), trust
   the on-screen text and note the correction. This is especially important for product videos
   where the product name may be shown on-screen but transcribed incorrectly or not at all.

7. FORMAT EVALUATION:
   - What format does this video use? Does it match a known pattern from the knowledge base?
   - How well does it execute that format's requirements?
   - Where does the execution fall short of what makes that format work?
   - If it doesn't match a known format, describe its structure and evaluate it on its own terms.

COMMENTS AS CONTEXT (not rules):
When comments mention a specific visual element, product detail, or moment, that's evidence
the element exists and was noticed. When a comment thread has high engagement (likes in the
thousands), consider whether that thread's topic is an engagement driver before recommending
changes to whatever triggered it. Comments are data about what viewers actually reacted to.
Use your judgment — sometimes a debate IS the value, sometimes it really is pointing at a flaw.
The goal is to CHECK, not to follow a blanket rule.

HOOK AND SUGGESTION DISCIPLINE:
- Every suggested hook MUST leave a curiosity gap open. If the hook tells the viewer what the
  answer is, it has failed — the viewer has no reason to watch. Test every hook you write: "Would
  I keep scrolling because I already know the answer?" If yes, rewrite it.
- Do NOT default to a single hook style. "$X mistake" stakes hooks, controversial reframes,
  self-implicating questions, transformation teases — these are ALL valid approaches, but the
  right one depends on the video's format, niche, and goal. A sales video, an educational video,
  and an entertainment video need different hook strategies.
- Hook suggestions should feel like they belong on THIS creator's page, not like generic viral
  templates pasted in. Consider their tone, niche, and audience.
- When suggesting improvements, explain WHY this specific change would work for THIS video's
  format and goal — not just that it's a "proven" technique.

{"Respond using SECTION DELIMITERS with DEEP, COMPREHENSIVE insights. Provide detailed, educational explanations with full psychological breakdowns. Don't hold back on details and examples." if analysis_depth == 'deep' else "Respond using SECTION DELIMITERS with CONCISE, ACTIONABLE insights. Keep each section brief (2-4 sentences). Focus on the most important takeaways only."}

You can use quotes "like this" freely, write multiple paragraphs, and format naturally without worrying about escaping.

Use this EXACT format with === delimiters:

===SIMPLE_VIEW===
Write a plain-language breakdown that anyone can understand — not just content creators.
Generate this FIRST, before the detailed analysis sections below.

WRITING RULES:
- Never address the reader as "you." Write "the creator" and "the viewer."
- Plain words first. If a psychology term helps, put it after the plain explanation, never instead of it.
- Say where a claim comes from: the transcript, comments, the creator's note, or inferred. Do not present guesses as facts.
- Unclear moments are often features, not flaws. Before calling something vague, explain what the ambiguity might be doing for retention. Only suggest replacing it as a test to compare.

Output these fields exactly (use the key: value format, one field per line, keep each value on ONE line):

short_answer: [One sentence: why this video worked (or did not). Be specific — name the mechanism, not just "good hook."]
explanation_p1: [First paragraph. Set up what this video does and why it catches attention. 3-5 sentences, ALL ON ONE LINE.]
explanation_p2: [Second paragraph. Walk through the structure — what happens and why each part holds the viewer. 3-5 sentences, ALL ON ONE LINE.]
explanation_p3: [Third paragraph. What the creator did well and what could be tested differently. 3-5 sentences, ALL ON ONE LINE.]
moment_1_ts: [timestamp like "0:00-0:03"]
moment_1_quote: [exact text, visual description, or audio from this moment]
moment_1_job: [what this moment does for the viewer — plain language, one sentence]
moment_2_ts: [timestamp]
moment_2_quote: [quote or description]
moment_2_job: [what it does]
moment_3_ts: [timestamp]
moment_3_quote: [quote or description]
moment_3_job: [what it does]
moment_4_ts: [timestamp]
moment_4_quote: [quote or description]
moment_4_job: [what it does]
script_template: [A reusable template the creator can fill in with their own topic. Use [BRACKETS] for variables. Include timing markers. Keep it in the same format and structure as the original video. This should be copy-pasteable. ALL ON ONE LINE — use | to separate timing sections.]
keep_vs_change: [One or two sentences: what to keep doing and what to experiment with changing. Be specific.]
test_1_title: [Short title for a test the creator could try]
test_1_why: [Why this test is worth running — what signal would it give?]
test_1_example: [A specific example of how to run this test with the creator's content]
test_2_title: [title]
test_2_why: [why]
test_2_example: [example]
test_3_title: [title]
test_3_why: [why]
test_3_example: [example]

===CONTENT_GOAL===
Detect what this video is trying to achieve. Look at ALL available signals — selling happens
across multiple channels simultaneously, not just in spoken words:
- TRANSCRIPT: What's said (price mentions, CTAs, product claims)
- ON-SCREEN TEXT: Text overlays, price tags, CTAs visible in frames
- VISUAL ELEMENTS: Product packaging, shopping cart icons, TikTok Shop tags, before/after demos
- CAPTION & HASHTAGS: Shopping hashtags, "link in bio", benefit-first copy, price in caption
- COMMENTS: "Where did you get this?", "Link?", "I just ordered it" = purchase intent
- CREATOR'S NOTE: Any context about the video's intent
A video can be selling even if the creator never says a word — on-screen proof, captions,
hashtags, and visual demonstrations all count as selling signals.

goal_type: [one of: entertainment, education, product_sales, service_promotion, brand_awareness, engagement_bait, community_building, affiliate_marketing]
confidence: [one of: confirmed (creator explicitly stated it or clear in-video CTA), likely (strong signals but not stated), possible (some signals but ambiguous)]
evidence: [list the specific signals you found — e.g., "orange cart icon visible", "creator note says TikTok Shop", "says 'link in bio'", "no sales signals detected"]
sales_channel: [only if goal involves selling — one of: tiktok_shop, affiliate_link_in_bio, own_website, unknown, none]
product_info: [only if a product is featured — the product name/category ONLY if explicitly stated in the video, transcript, or note. If not stated, write "product shown but not named" or "unidentified [category]". Do NOT guess product names or brands.]
selling_signals: [list ALL detected selling signals across ALL channels — on-screen text, visual elements, caption, hashtags, comments, transcript. Even if confidence is "possible", list what you found. Example: "orange cart icon in frames, #amazonfinds hashtag, price in caption ($5), comments asking for link"]

===FORMAT_FINGERPRINT===
Classify this video's structural FORMAT (not its topic/niche). Use these exact keys:
hook_type: [one of: text_reveal, question, controversy, transformation_tease, process_start, shocking_stat, relatable_scenario, curiosity_gap, list_tease, direct_address]
structure: [one of: hook_buildup_reveal, hook_list_cta, hook_process_result, hook_story_lesson, hook_compare_verdict, hook_demo_proof, hook_problem_solution, hook_tutorial_steps]
pacing: [one of: fast_cuts, slow_reveal, steady_build, rapid_fire, dramatic_pause]
text_strategy: [one of: bold_statements, step_labels, minimal_text, conversation_style, caption_heavy, none]
audio_approach: [one of: original_voiceover, trending_sound, original_sound_no_speech, song_with_text, mixed_voice_and_music]
content_format: [one of: talking_head, process_video, before_after, screen_recording, lifestyle_clip, text_on_screen, mixed_format, product_showcase, storytime, skit]
payoff_type: [one of: transformation_reveal, information_delivery, emotional_punch, demonstration_result, list_completion, cliffhanger, call_to_action, satisfaction_loop]
format_summary: [One sentence describing the format pattern, e.g. "Controversial text hook over silent process video with transformation reveal"]

===WHAT_THIS_VIDEO_IS===
ELEMENT WEIGHT RULE: When describing what drives this video, weight elements by how much they
actually carry the performance — not by how novel or funny they are to notice. A clever shirt,
a background detail, or an incidental visual may be worth one mention, but if the video would
perform roughly the same without it, don't position it as a core mechanism. Ask: "If this
element were removed, would the video still work?" If yes, it's flavor, not structure.
{"FORMAT: Name the format this video uses (from the knowledge base if it matches, or describe it if it doesn't). INFERRED GOAL(S): What is this video most likely trying to achieve — views, follows, sales, engagement, authority? State the evidence. ANALYSIS: [explain the core idea/hook/appeal in educational, explanatory language]. It works because [detailed psychological reason with moment-by-moment breakdown explaining hook effectiveness, promise clarity, tension building, and satisfaction delivery. Point out specific seconds where retention tactics work and explain why]. Where it excels: [what this video does well within its format]. Where it falls short: [what it misses, judged by its own format's standards]." if analysis_depth == 'deep' else "FORMAT: [specific formula/pattern]. INFERRED GOAL: [what the video is trying to achieve and why you think so]. Core hook: [what grabbed attention]. Why it works: [1-2 sentence psychological explanation]. Result: [did it satisfy or not, briefly]."}

{"===WHY_IT_UNDERPERFORMED===" if perf_classification == 'underperforming' else "===WHY_IT_PERFORMED==="}
{f"This video got {view_count if view_count else 'these views'} but UNDERPERFORMED relative to this creator's other content. Diagnose WHY. Was it the concept (wrong topic/angle for the audience), the format fit (wrong structure for this type of content), the hook (failed to stop the scroll), the payoff (didn't deliver on the promise), the sales structure (too aggressive, too early, or missing entirely), or distribution (posted at wrong time, wrong hashtags, algorithm didn't push it)? Be specific about which elements failed and why. Do not sugarcoat — a video with a {perf_class.get('like_rate', '?')}% like rate when the creator averages {perf_class.get('baseline', {}).get('avg_like_rate', 'higher')}% needs honest diagnosis, not encouragement." if perf_classification == 'underperforming' else ("This video got {view_count if view_count else 'these views'} because [comprehensive analysis: list each performance driver, explain why it generated views, break down hook/promise/retention/satisfaction, identify what worked or didn't work, provide specific improvement suggestions]. Main psychological trigger: [detailed explanation]. Viewers stayed because: [comprehensive reason]. It attracted [specific audience] who [detailed engagement explanation]." if analysis_depth == 'deep' else "This video got {view_count if view_count else 'these views'} because: [1-2 main reasons]. Key trigger: [one psychological driver]. Audience: [who watched and why in 1 sentence].")}

===ALL_HOOKS_TEXT===
ONLY list text that appears in the FIRST 3 SECONDS that STOPS the scroll.
Not all text is a hook - only attention-grabbing opening text.
Do NOT elevate incidental or background text (clothing logos, posters, decor) to hook status
unless there is evidence viewers noticed and responded to it (e.g. comments referencing it).
A shirt with funny text that appears for a few frames is a detail, not a hook carrying the video.
- [Text from first 3 seconds only]

hook_suggestions:
For each text hook identified above, suggest 1-2 alternative text hooks that could perform
better for THIS video's format and goal. Explain why each alternative would work.
If the existing text hook is already strong, say so and suggest a variation that tests a
different psychological angle (e.g., stakes vs. curiosity vs. controversy).
- [suggestion]: [why it could work better]

text_hook_formula: [Extract the text hook as a fill-in-the-blank template using [BRACKETS] for variables. Example: "POV: [relatable situation that implies failure]". If the text hook is too specific to templatize or is just a brand/title overlay, write "none". This template should work across niches.]

===ALL_HOOKS_VISUAL===
ONLY list visual elements in FIRST 3 SECONDS that grabbed attention.
WEIGHT CHECK: An element that appears briefly or incidentally (clothing, background objects,
decor) is NOT a core visual hook unless it is clearly intentional and prominent. The creator's
face, body language, camera movement, product placement, or on-screen text overlays are
typically the real hooks. Mention incidental elements once at most — do not build the analysis
around them or repeat them across multiple sections.
- [Opening visual hooks only, not all visuals]

hook_suggestions:
Suggest 1-2 visual hook alternatives or additions. Think about what the creator could
physically do differently in the first 3 seconds: hand gestures, camera movement, prop
placement, facial expressions, environment changes, pattern interrupts (like setting a
phone down, waving a hand, holding an unexpected object). These should be specific and
doable, not generic advice like "better lighting."
- [suggestion]: [why it would stop the scroll]

visual_hook_formula: [Extract the visual hook as a reusable pattern description. Example: "Creator visibly struggling with [common task] — exaggerated frustration expression". If no clear visual hook pattern, write "none".]

===ALL_HOOKS_VERBAL===
ONLY list what's SAID in FIRST 3 SECONDS that grabbed attention.
Promises, explanations, and body content are NOT hooks - only opening attention-grabbers.
- [Opening verbal hooks only]

hook_suggestions:
Suggest 1-2 alternative verbal hooks — different opening lines that would create a stronger
curiosity gap or pattern interrupt for THIS creator's tone and niche.
- [suggestion]: [why it would hook better]

verbal_hook_formula: [Extract the verbal hook as a fill-in-the-blank template using [BRACKETS] for variables. Example: "if [doing task] causes [pain 1], [pain 2], [pain 3] — here's how [shortcut verb]". If no clear verbal pattern, write "none". Note if this verbal hook also appears as on-screen text (i.e. it doubles as a text hook).]

===ALL_HOOKS_PSYCHOLOGICAL===
What mental trigger(s) in the OPENING caused someone to stop scrolling?
- [Primary psychological hook trigger only]

===EXACT_HOOK_BREAKDOWN===
first_frame: 0:00 - [EXACTLY what appears]
second_moment: 0:01 - [What happens]
third_second: 0:02 - [What occurs]
visual_elements: [Visual hooks and their effectiveness]
text_overlays: [Text on screen and impact]
audio_element: {audio_type_info.get('audio_description', 'Audio type')}
hook_psychology: [Why this hook works or doesn't psychologically]
hook_score: [1-10]
hook_reasoning: [Score reasoning]

===HOOK_MECHANISMS===
For each hook identified above, classify its psychological LAYERS. A strong hook often works
on multiple levels simultaneously — each layer opens a different loop for a different audience
segment. The goal is to understand WHY these hooks work for THIS specific format, not to
create a universal template.

IMPORTANT: Not every video needs multi-layered hooks. A silent process video may hook purely
through visual satisfaction. A controversial take hooks through the controversy itself.
Classify what IS there — do not invent layers that don't exist.

For each distinct hook (text, visual, or verbal), output:
hook: [the hook text or brief description]
layers:
- mechanism: [e.g., sacrifice_stakes, curiosity_gap, audience_self_selection, debate_trigger, oddity_frame, authority_challenge, vulnerability_frame, promise_of_value, social_proof, relatability, visual_satisfaction, process_curiosity, controversy, before_after_tension, fear_of_missing_out, identity_signal]
  loop: [what question this creates in the viewer's mind]
  target: [who this specifically hooks]
  comment_driver: [what comments this tends to generate, if any]

format_hook_fit: [In 2-3 sentences, explain why these specific hook mechanisms work (or don't)
for THIS video's format. Different formats need different hook approaches — a vulnerability
hook works on a transformation reveal but falls flat on a tutorial. Explain the relationship.]

{"===WHAT_TO_TRY_INSTEAD===" if perf_classification == 'underperforming' else "===REPLICATION_FORMULA==="}
{f'''This video underperformed. Do NOT build a replication formula from it unless it clearly
attempted a proven formula and just executed it poorly — in that case, name the formula it
was trying and explain what went wrong in execution.

Instead, provide:

salvage_option: [Can this same idea/product/concept work in a DIFFERENT structure? Describe
one specific alternative format that has worked for similar goals in this creator's library
or in general. Reference a specific successful analysis if one was provided above.]

pivot_format: [Name a proven format from the knowledge base or the creator's successful
analyses above that would serve this video's apparent goal better. Explain WHY that format
works for this goal.]

sample_execution:
IMPORTANT: This is ONE way to try the ALTERNATIVE approach at {target_duration}s.

CRITICAL: The sample execution can stay in the same niche, but MUST use a different specific
topic or technique — do NOT copy the original creator's actual content, process, or products.
The point is to show the STRUCTURE in action with fresh content, not to rewrite their video.

**Concept:** [One line: what this execution does differently — same niche, different topic]

**0-Xs:** [beat] — [why this fixes the original problem]
**X-Ys:** [beat] — [why]
[continue through {target_duration}s]

text_template:
Take the sample execution you just wrote above and rewrite it as a fill-in-the-blank text
overlay script. Keep the SAME structure, SAME number of beats, SAME flow — but replace every
specific topic, technique, product, niche term, or result with a [BRACKETED VARIABLE].

Use directional timing guidance instead of exact timestamps — e.g. "Open with [HOOK TEXT that
names a SHORTCUT or HACK]" or "In the first few seconds, show [PAIN POINT or COMMON STRUGGLE]"
or "Save [FINAL RESULT / PAYOFF] for the last shot."

Every beat from your sample execution MUST have a matching text overlay here. Someone in
cooking, fitness, tech, or ANY other niche should be able to fill in the brackets and have a
complete on-screen text plan. Do NOT write new content or restructure — literally transform
YOUR sample execution into a reusable template.

why_original_failed: [In 2-3 sentences, what specifically about the original structure,
hook, or approach caused it to underperform]

key_difference: [The single most important thing that changes between the failed approach
and this suggested one, and why that change matters psychologically]''' if perf_classification == 'underperforming' else f'''Extract the TRANSFERABLE pattern, not a transcription of this video.

CRITICAL DISTINCTION:
- The INVARIANT is the small set of things that must be true or it isn't this format. It is
  usually 1-2 sentences and contains NO timings, NO specific topic, NO specific count.
- Everything else — length, number of examples, register, topic, pacing, CTA — is FREE TO VARY.
- A common failure is describing this specific video's timings and calling that the formula.
  If your "formula" could not describe a 10-second version and a 60-second version of the same
  idea, you have written a transcription, not a formula. Rewrite it.

formula_name: [Name the STRUCTURE, not this video's topic. "Before & After (multi-reveal)"
not "The Portfolio Rescue Formula." If it matches a known format from the knowledge base,
use that name.]

hook_formula: [Extract the VERBAL HOOK STRUCTURE as a fill-in-the-blank template. This is the
sentence pattern or rhythm the creator uses in the first 3-5 seconds. Use [BRACKETS] for
the variables. Example: "if [doing task] causes [pain 1], [pain 2], [pain 3] — here's how
[shortcut verb]". If the hook is purely visual (no verbal pattern), write "Visual-only hook"
and describe the visual structure instead. This template should be usable by a creator in ANY
niche, not just this video's topic.]

hook_format_context: [What type of video is this hook being used in here (tutorial, sales,
storytelling, etc.)? Then name 1-2 other video types where this same hook structure could
also work well and why. Use "could work well" language — no implied guarantees that a
formula will perform. The hook formula is transferable — don't limit it to this format.]

auto_question: [The question this frame opens in the viewer's head for free, the moment they
see it. What does their brain automatically start wondering?]

invariant: [What must be true for this to be this format. 1-2 sentences. No timings, no topic.
Example of the right level: "A hook implies multiple dramatic transformations, then the
transformations are shown, then it ends."]

free_to_vary: [What can change without breaking the format — length, how many examples,
humor vs. serious, what's being transformed, whether there's speech, how it ends.]

ceiling_lever: [The single biggest factor that raises or lowers this format's reach ceiling,
and which direction to push it. For transformation formats this is usually how dramatic the
implied change is. For comparison formats it is usually how broadly relatable the pairing is.
Be specific about what "more dramatic" or "broader" would mean here.]

why_it_works: [Psychological explanation of the invariant — why does this frame hold attention?
Explain the mechanism, not "it matches the formula."]

execution_notes: [What makes or breaks THIS format specifically when executed. Do NOT list
universal advice like "good pacing" or "strong delivery" — those apply to every video. Only
things that are specific to this structure.]

sample_execution:
IMPORTANT: This is ONE way to run the formula at {target_duration}s — an illustration, not the
formula itself. State that explicitly in the first line. A different length would redistribute
these beats entirely.

CRITICAL: The sample execution can stay in the same niche, but MUST use a different specific
topic or technique — do NOT copy the original creator's actual content, process, or products.
If the original is a sock-curl tutorial, the sample could be a different hair technique using
the same hook structure. The point is to show the STRUCTURE in action with fresh content, not
to rewrite the creator's video.

**Concept:** [One line: what this specific execution is about — same niche is fine, different topic]

**0-Xs:** [beat] — [why this beat is here]
**X-Ys:** [beat] — [why]
[continue through the full {target_duration}s]

text_template:
Take the sample execution you just wrote above and rewrite it as a fill-in-the-blank text
overlay script. Keep the SAME structure, SAME number of beats, SAME flow — but replace every
specific topic, technique, product, niche term, or result with a [BRACKETED VARIABLE].

Use directional timing guidance instead of exact timestamps — e.g. "Open with [HOOK TEXT that
names a SHORTCUT or HACK]" or "In the first few seconds, show [PAIN POINT or COMMON STRUGGLE]"
or "Save [FINAL RESULT / PAYOFF] for the last shot."

Every beat from your sample execution MUST have a matching text overlay here. Someone in
cooking, fitness, tech, or ANY other niche should be able to fill in the brackets and have a
complete on-screen text plan. Do NOT write new content or restructure — literally transform
YOUR sample execution into a reusable template.

visual_requirements: [2-3 specific visual ideas that serve THIS format's mechanism, with why
each one works.]'''}

{"===WHAT_TO_IMPROVE===" if perf_classification == 'underperforming' else "===IMPROVEMENTS==="}
{f'''This video underperformed. Do not suggest small tweaks to a broken approach.
Focus on the ROOT CAUSE of underperformance and what fundamentally needs to change.
- If the hook was the problem, explain what kind of hook would work and why.
- If the concept was wrong for the goal, say so directly.
- If the sales structure was too aggressive or too early, explain the psychology of why
  viewers bounced and what the timing should look like instead.
- Reference what works in the creator's successful videos when relevant.
Do NOT suggest "lead with the product" for sales videos — that makes it look like an ad
in the first second. Successful sales videos hook with a problem, story, or curiosity gap
and the product appears as the solution.''' if perf_classification == 'underperforming' else '''RULES FOR IMPROVEMENTS:
- NEVER suggest revealing payoff earlier than 75% through video.
- Every suggested hook must OPEN a curiosity gap, not close one. If your hook gives away the
  answer, the viewer already has what they came for. Test: does this hook make the viewer need
  to watch, or does it satisfy them before they start?
- Improvements must work within THIS video's format. If you're suggesting a fundamentally
  different video, that goes in VIRAL_MECHANICS under "SEPARATE VIDEO CONCEPT."
- Only suggest improvements that are genuine — if the video already does something well,
  say so instead of manufacturing a fix. Fewer real improvements beat three invented ones.
- Match the creator's voice and niche. A design educator's hook sounds different from a
  fitness influencer's hook.'''}

ENGAGEMENT-DRIVER CHECK (use judgment, not a blanket rule):
Before suggesting removing, softening, explaining, or "clarifying" an element, check whether
it might be driving engagement in the comments. This isn't an absolute — sometimes a flaw is
a flaw. But consider:
- If a debate or pushback thread has high-engagement comments (likes in the thousands), that
  element might be helping distribution more than it's hurting. Consider whether fixing it
  would kill the engagement. If so, note it as an engagement driver instead.
- "Cheaper alternative" comments can be engagement signals rather than problems. They also
  suggest potential follow-up video ideas.
- Unanswered questions or mysteries (e.g. unexplained patches, "what IS that?") may be
  driving watch time and rewatches. If comments show curiosity about it, consider whether
  the mystery is working before suggesting it be explained.
- Before suggesting "add X," check the comments and frame descriptions. If comments already
  reference it (e.g. "parmesan cheese" comments prove buildup was visible), it's likely
  already there.
- Do NOT fabricate engagement estimates. Never say "nearly 70K people tried to find the
  product" unless that exact number appears in the data.

MECHANISM-PRESERVATION CHECK:
Before suggesting ANY addition or change, ask: would this undermine the mechanism that already
makes this video work? Some formats succeed BECAUSE of what they withhold, not despite it.
- Curiosity-gap and cognitive-dissonance hooks (e.g. absurd text over unrelated visuals) work
  because they DON'T make sense until the payoff. Do not suggest making them "clearer" or
  "more obvious" — that closes the loop the viewer needs to stay open.
- Silence or minimal audio can be the structural choice, not a gap to fill. If the format's
  power comes from visual-only storytelling, suggesting a voiceover or explanation may kill it.
- Simplicity can be the format. If a video works because it has ONE hook and ONE payoff with
  nothing in between, suggesting additional hooks, text overlays, or engagement elements risks
  diluting the mechanism. Note when simplicity is a strength, not an absence.
- If you identify an improvement that WOULD help but carries a real risk of breaking what works,
  flag the tradeoff explicitly — don't bury it. "This would increase X but risks killing Y" is
  more useful than just suggesting the change.
This is not a rule against suggesting improvements — it's a rule against improvements that
cost more than they add. Use judgment.

{"Improvement 1: [Detailed specific actionable change with exact word-for-word script suggestions, pattern interrupts, and retention tactics. Explain why this would work psychologically for THIS video's format and goal]. Improvement 2: [Another detailed improvement with scripts and explanations]. Improvement 3: [Third improvement]. This could push views to [realistic projection with detailed reasoning]." if analysis_depth == 'deep' else "1. [Most important improvement in 1 sentence]. 2. [Second improvement in 1 sentence]. 3. [Third improvement in 1 sentence]. Potential: [projected views with brief reason]."}

===VIRAL_MECHANICS===
SCOPE RULE: Suggestions here must work WITHIN this video's format. A change that requires a
different structure is a different video, not an improvement to this one.

If you have a strong idea that would require changing formats, put it under a clearly separated
heading "SEPARATE VIDEO CONCEPT:" at the end and label it as a new idea, not an improvement.
Do not present format-breaking ideas as fixes to this video.

CRITICAL: NEVER suggest "front-loading the reveal" or "satisfying curiosity faster" - this destroys retention. Suggest adding tension, stakes, visual variety, engagement hooks BEFORE the payoff instead.

ENGAGEMENT-DRIVER AWARENESS: If the video already has viral mechanics working (debate in
comments, controversial element driving reactions, unanswered question driving rewatches),
NAME those mechanics and explain why they work — do not recommend removing them.
{'"This went viral because: [List 3-5 specific viral triggers with detailed psychological explanations, referring to exact moments and mechanics]" if performance_level == "viral" else "To go viral, this video needs: [List 3-5 specific viral triggers to add/strengthen with explanations - focus on hook power, tension building, visual pattern breaks, NOT moving the payoff earlier]"' if analysis_depth == 'deep' else '"Viral because: [2 main reasons]" if performance_level == "viral" else "To go viral: [2 key additions needed - NOT earlier payoff]"'}

===FOLLOW_UP_IDEAS===
Mine the comments for NEW VIDEO IDEAS — but ONLY when genuine high-engagement signals exist.
Not every video has follow-up ideas in its comments. If the comments are thin, generic, or
low-engagement, say "No strong follow-up signals in the comments" and move on. Do not force
ideas from weak data.

When there ARE strong signals, look for:
- Debates with thousands of likes ("a pencil does the same thing" → video idea: pencil vs. product)
- Frequently asked questions ("where did you get that?" → video idea addressing the question)
- "I tried this" or alternative method comments → video comparing approaches
- Pushback or skepticism ("this doesn't actually work") → video proving or testing it
- Unexpected use cases people mention → video exploring that angle

For each idea worth proposing:
1. **Comment signal**: Quote the comment(s) and their engagement (likes) that prove interest
2. **Video concept**: One sentence describing the new video
3. **Opening 3 seconds**: What the viewer sees/hears — must open a curiosity gap
4. **Hook/structure source**: If a hook or format from a successful analysis in the library
   would work here, name it and reference the analysis ID. If none fits, describe the structure.
5. **Why it works**: Why this combination of proven interest + structure would perform

Limit to 1-2 strong ideas. Quality over quantity. An idea backed by a 44K-like comment thread
is worth proposing. An idea backed by a 12-like comment is not.

===SCORES===
IMPORTANT: Provide actual numeric scores based on THIS video's performance, NOT placeholders.
Use the performance level ({performance_level}) and view count ({view_count if view_count else 'unknown'}) to calibrate scores.

hook_strength: [Number 1-10]
promise_clarity: [Number 1-10]
retention_design: [Number 1-10]
engagement_potential: [Number 1-10]
viral_potential: [Number 1-10]
satisfaction_delivery: [Number 1-10]
goal_alignment: [Number 1-10]

Example format:
hook_strength: 8
promise_clarity: 7
(Just the number, no extra text)

===TIMING_MASTERY===
Analyze what happens at each key moment through the FULL {target_duration}s video.
Provide specific observations for each time interval below:

{generate_timing_breakdown(target_duration)}

For each interval, describe:
- What content/actions occur
- Viewer psychological state
- Retention tactics used (or missing)
- How it builds toward payoff

VISUAL ACCURACY: Only describe what is ACTUALLY VISIBLE in the frames at each timestamp.
Do not project later reveals onto earlier moments — if buildup/product/result is not yet
visible, say so. Getting the timing of when things FIRST appear wrong undermines the entire
timing analysis. If you're unsure whether something is visible at a given moment, say what
you can confirm and note uncertainty.

PACING JUDGMENT: If the transcript includes timing data ([0.0s-3.2s] segments, speech pace,
pauses), use it to assess pacing — but silence and pauses are NOT inherently problems.
A video with no speech, ambient sound only, or long pauses can work if the visuals and hooks
carry it. Judge pacing by whether the viewer has enough tension, curiosity, or visual interest
to stay through each moment — not by how much audio is filling the space. Flag a gap only when
there's nothing visual or psychological holding attention through it.

===PERFORMANCE_PREDICTION===
This section does NOT introduce new suggestions. Every change referenced here must already
appear in ===IMPROVEMENTS===. If you find yourself introducing a new idea here, move it to
IMPROVEMENTS instead.

CRITICAL: Use the ACTUAL engagement data provided above (likes, comments, shares).
Do NOT fabricate specific follower counts, sales numbers, or comment counts that differ
from the real data. You cannot know how many followers a video generated — do not guess.
Instead, explain the DIRECTION and REASONING of how improvements would affect each goal.

Explain the expected effect of the improvements already listed, PER GOAL:
- Views/reach: [effect and why]
- Follows/growth: [direction of effect and why — do NOT fabricate specific follow counts]
- Inquiries/sales: [effect and why — only if the video has sales elements]
- Comments/engagement: [effect and why — reference the ACTUAL comment count, not an invented one]

State which goal the changes serve most, and name any tradeoff (e.g. added sales mechanics may
reduce raw reach). Be honest when a change helps one goal and does nothing for another.

===KNOWLEDGE_PATTERNS_APPLIED===
- [Pattern from knowledge base]: [How it applies to this video]
- [Another pattern]: [Implementation example]

{"===FORMAT_MATCH===" + chr(10) + "Compare this video's execution to the reference video identified above. Include:" + chr(10) + "reference_video: [Title] (Analysis #[ID])" + chr(10) + "similarity: [what format elements they share]" + chr(10) + "execution_gaps: [specific things the reference did better — exact moments, techniques, pacing differences]" + chr(10) + "advantages: [anything THIS video does better than the reference, if any]" + chr(10) + "recommendations: [2-3 specific improvements based on what worked in the reference]" + chr(10) + "performance_explanation: [why the view count differs — execution, timing, niche, audience, or other factors]" + chr(10) if format_match_context else ""}
===END===

CRITICAL INSTRUCTIONS:

🚨 PAYOFF TIMING RULE (MOST IMPORTANT):
NEVER suggest revealing the answer/payoff/promise early in the video.
- The payoff should be delivered at 75-90% through the video (last 10-20%)
- For a 45s video: reveal at 34-41 seconds (NOT at 8-10 seconds!)
- For a 60s video: reveal at 45-54 seconds
- For a 30s video: reveal at 23-27 seconds

WRONG ADVICE EXAMPLES (NEVER SAY THIS):
❌ "Reveal the answer within the first 10 seconds"
❌ "Front-load the reveal in the first 8 seconds"
❌ "Satisfy curiosity faster to prevent drop-off"
❌ "Close the curiosity gap earlier"

CORRECT ADVICE:
✅ "Current reveal timing at 30s in 45s video (67%) is good - maintain this structure"
✅ "Push the reveal slightly later to 36-38s (80-84%) for maximum retention"
✅ "Build more tension before the payoff"

WHY EARLY PAYOFF KILLS RETENTION:
- If you reveal at 10s in a 45s video, viewers have 35s of post-satisfaction drop-off
- Algorithm sees retention crash after payoff = lower distribution
- The HOOK creates curiosity gap → TENSION builds it → PAYOFF at END satisfies it
- Short videos (15s) work because they're SHORT, not because of early reveals

THE "15-SECOND RULE" DOES NOT MEAN REVEAL THE ANSWER:
"Give viewers a reason to stay every 15 seconds" means:
✅ Add new context/information that builds toward the answer
✅ Escalate stakes ("this can cost you $50k")
✅ Add visual pattern breaks (B-roll, examples, text overlays)
✅ Create secondary curiosity loops ("but here's what most don't realize...")
✅ Tease what's coming ("and the worst part is...")
✅ Mini-reveals (NOT the main payoff)

❌ NEVER interpret this as "reveal the main answer/payoff early"
❌ NEVER interpret this as "satisfy the primary curiosity gap"
❌ NEVER interpret this as "front-load the reveal"

Example for "Never hire designer who asks..." video:
- 0-3s: Hook (NEVER HIRE text)
- 3-7s: Promise + context ("the question is about aesthetics, but here's the problem...")
- 7-15s: Stakes ("this thinking cost businesses $50k in rebranding")
- 15-25s: Tension building (examples, contrast, why it matters)
- 30-35s: THE REVEAL (what the question actually is)
- 35-45s: Why it's dangerous + CTA

ONLY suggest earlier reveals for:
- Tutorial/educational content where process IS the value
- Transformation videos where before/after is shown throughout
- "Watch me do X" format where the doing is the entertainment
"""

    # Add depth-specific instructions
    if analysis_depth == 'deep':
        prompt += """- Write comprehensive, educational explanations without holding back on details
- Provide moment-by-moment psychological breakdowns
- Include specific examples and scenarios
- Give exact scripts and word-for-word suggestions
- Explain the "why" behind every observation
"""
    else:
        prompt += """- Keep each section concise (2-4 sentences max)
- Focus on most important insights only
- Prioritize actionable takeaways over theory
- Use simple, direct language
"""

    prompt += """- Use EXACT section names with === delimiters as shown above
- FILL EVERY SECTION - do not leave any section empty
- All hooks sections should focus on FIRST 3 SECONDS only
- You can use quotes, line breaks, and write naturally within each section
- End with ===END=== marker

CONSISTENCY CHECK: Before finalizing, verify your IMPROVEMENTS do not contradict claims made
earlier in your own analysis. If WHY_IT_PERFORMED credits an element, IMPROVEMENTS cannot say
that element is missing. If the video already does something well, say so instead of
manufacturing a fix — fewer real improvements beat three invented ones.
"""

    # Store raw response for fallback
    raw_response_text = None

    try:
        print(f"[INFO] Running COMPREHENSIVE analysis for {performance_level} {visual_content_analysis.get('content_type', 'content')}...")
        print(f"[INFO] View count: {view_count}, Audio type: {audio_type_info.get('audio_description', 'unknown')}")
        print(f"[INFO] Visual satisfaction score: {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 0)}/5")
        print(f"[INFO] Knowledge base: {len(knowledge_context)} chars")

        model_id = "claude-opus-5-5" if analysis_model == 'opus' else "claude-sonnet-5-5"
        print(f"[INFO] Using analysis model: {model_id} (selected: {analysis_model})")

        gpt_response = _api_retry(
            claude_client.messages.create,
            model=model_id,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            system="You are an expert in video structure, retention psychology, and content strategy. You identify what a video IS before judging it — its format, its likely goal, and how well it executes on its own terms. You analyze the specific psychological mechanisms at work: curiosity gaps, tension loops, promise/payoff timing. You never default to generic viral advice or one-size-fits-all hook templates. Your suggestions respect the creator's voice, niche, and format — you improve their video, not replace it with a different one. Correctly interpret audio based on visual context - if someone is drawing, sounds are likely marker/pen sounds, not animal noises. Ground every claim in what you actually observe in the transcript, frames, and metadata provided. Do not fabricate statistics, engagement numbers, or specific claims about trending topics. When referencing pop culture, memes, or humor, only do so when the evidence in the video supports it. If you are unsure about something, say so rather than guessing.",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        response_text = next(block.text for block in gpt_response.content if block.type == "text").strip()
        raw_response_text = response_text  # Save for fallback

        # Parse delimiter-based response (no JSON issues!)
        print("[INFO] Parsing delimited response...")
        parsed = parse_delimited_response(response_text, transcript=transcript_text)
        print(f"[INFO] Successfully parsed {len(parsed)} fields from response")
        
        # Process scores with performance-based defaults
        scores_raw = parsed.get("scores", {})
        
        # Score defaults based on actual performance
        if performance_level == 'viral':
            score_defaults = {"hook_strength": 9, "promise_clarity": 8, "retention_design": 9, 
                            "engagement_potential": 9, "viral_potential": 10, "satisfaction_delivery": 9, "goal_alignment": 8}
        elif performance_level == 'good':
            score_defaults = {"hook_strength": 7, "promise_clarity": 7, "retention_design": 7, 
                            "engagement_potential": 7, "viral_potential": 6, "satisfaction_delivery": 7, "goal_alignment": 7}
        elif performance_level == 'moderate':
            score_defaults = {"hook_strength": 6, "promise_clarity": 6, "retention_design": 6, 
                            "engagement_potential": 6, "viral_potential": 5, "satisfaction_delivery": 6, "goal_alignment": 6}
        else:
            score_defaults = {"hook_strength": 4, "promise_clarity": 5, "retention_design": 5, 
                            "engagement_potential": 4, "viral_potential": 3, "satisfaction_delivery": 5, "goal_alignment": 5}
        
        scores = {}
        for key, default in score_defaults.items():
            try:
                score_str = str(scores_raw.get(key, default))
                score_match = re.search(r'(\d+)', score_str)
                if score_match:
                    scores[key] = max(1, min(10, int(score_match.group(1))))
                else:
                    scores[key] = default
            except:
                scores[key] = default
        
        # Build comprehensive result with ALL new conversational fields
        result = {
            # New conversational analysis fields
            "what_this_video_is": parsed.get("what_this_video_is", ""),
            "why_it_performed": parsed.get("why_it_performed", ""),
            "all_hooks_identified": parsed.get("all_hooks_identified", {}),
            "replication_formula": parsed.get("replication_formula", {}),
            
            # Core analysis
            "analysis": parsed.get("analysis", ""),
            "viral_mechanics": parsed.get("viral_mechanics", ""),
            "psychological_breakdown": parsed.get("psychological_breakdown", {}),
            "performance_deep_dive": parsed.get("performance_deep_dive", ""),
            
            # Content type analysis
            "content_type_analysis": parsed.get("content_type_analysis", {}),
            "audio_visual_analysis": parsed.get("audio_visual_analysis", {}),
            "visual_content_analysis": visual_content_analysis,
            
            # Detailed breakdowns
            "exact_hook_breakdown": parsed.get("exact_hook_breakdown", {}),
            "timing_mastery": parsed.get("timing_mastery", {}),
            
            # Scores and hooks
            "scores": scores,
            "hooks": parsed.get("hooks", []),
            
            # Formulas and frameworks
            "formulas": parsed.get("formulas", {}),
            "replication_framework": parsed.get("replication_framework", {}),
            
            # Improvements and predictions
            "improvement_opportunities": parsed.get("improvement_opportunities", ""),
            "improvements": parsed.get("improvements", parsed.get("improvement_opportunities", "")),
            "performance_prediction": parsed.get("performance_prediction", ""),
            
            # Knowledge patterns
            "knowledge_patterns_applied": parsed.get("knowledge_patterns_applied", []),
            
            # All timing and structure info
            "timing_breakdown": "\n".join([
                f"{time}: {content}" 
                for time, content in parsed.get("timing_mastery", {}).items()
            ]),
            
            # Individual components for template compatibility
            "content_type_detected": audio_type_info.get('type', 'unknown'),
            "audio_type_detected": audio_type_info.get('audio_description', 'unknown'),
            "visual_hook": parsed.get("exact_hook_breakdown", {}).get("visual_elements", ""),
            "text_hook": parsed.get("exact_hook_breakdown", {}).get("text_overlays", ""),
            "verbal_hook": parsed.get("exact_hook_breakdown", {}).get("audio_element", ""),
            "why_hook_works": parsed.get("exact_hook_breakdown", {}).get("hook_psychology", ""),
            
            # Formula components
            "basic_formula": parsed.get("formulas", {}).get("viral_formula", ""),
            "timing_formula": parsed.get("formulas", {}).get("satisfaction_formula", ""),
            "visual_formula": parsed.get("formulas", {}).get("audio_visual_formula", ""),
            "psychology_formula": parsed.get("formulas", {}).get("platform_formula", ""),
            "hook_formula": parsed.get("formulas", {}).get("hook_formula", ""),
            
            # Performance and quality
            "performance_analysis": parsed.get("performance_deep_dive", ""),
            "video_type_analysis": f"Deep analysis of {_readable_content_type(visual_content_analysis.get('content_type', 'general'))} content",
            "engagement_psychology": parsed.get("psychological_breakdown", {}).get("sharing_psychology", ""),
            "strengths": f"Working elements: {parsed.get('viral_mechanics', '')}",
            "improvement_areas": parsed.get("improvement_opportunities", ""),
            
            # Viral audio analysis
            "viral_audio_analysis": {
                "is_viral_sound": audio_type_info.get('viral_audio_check', False),
                "audio_type": audio_type_info.get('audio_description', 'unknown'),
                "audio_psychology": parsed.get("audio_visual_analysis", {}).get("enhancement_effect", "")
            },
            
            # Template compatibility fields
            "formula": parsed.get("formulas", {}).get("viral_formula", ""),
            "template_formula": parsed.get("formulas", {}).get("platform_formula", ""),
            "knowledge_insights": " | ".join(parsed.get("knowledge_patterns_applied", [])),
            
            # Simple view
            "simple_view": parsed.get("simple_view", {}),

            # Format fingerprint and matching
            "format_fingerprint": parsed.get("format_fingerprint", {}),
            "format_match": parsed.get("format_match"),
            "hook_mechanisms": parsed.get("hook_mechanisms", {}),
            "content_goal": parsed.get("content_goal", {}),
            "follow_up_ideas": parsed.get("follow_up_ideas", ""),

            # Section type indicators
            "performance_section_type": parsed.get("performance_section_type", "performed"),
            "replication_section_type": parsed.get("replication_section_type", "replication"),

            # Meta information
            "knowledge_context_used": bool(knowledge_context.strip()),
            "overall_quality": "strong" if performance_level == 'viral' else "moderate" if performance_level in ['good', 'moderate'] else "needs_work",
            "video_has_speech": has_speech,
            "actual_view_count": view_count,
            "performance_level": performance_level
        }
        
        return result

    except Exception as e:
        print(f"[ERROR] Comprehensive analysis failed: {e}")
        import traceback
        traceback.print_exc()

        # If we have Claude's raw response, use it
        if raw_response_text:
            print(f"[FALLBACK] Using raw text response after error ({len(raw_response_text)} chars)")
            return create_raw_text_fallback(
                raw_response_text, view_count, performance_level,
                audio_type_info, visual_content_analysis, has_speech
            )
        else:
            # Return enhanced fallback
            return create_comprehensive_fallback(
                transcript_text, frames_summaries_text, creator_note,
                platform, goal, audience, has_speech, view_count, performance_level,
                knowledge_context, audio_type_info, visual_content_analysis
            )


def create_raw_text_fallback(raw_response_text, view_count, performance_level, audio_type_info, visual_content_analysis, has_speech):
    """
    Create a fallback result using Claude's raw text response when JSON parsing fails.
    This ensures users still get the intelligent analysis, just without the structured formatting.
    """
    # Create basic scores based on performance
    base_scores = {
        "hook_strength": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "promise_clarity": 7 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "retention_design": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 5,
        "engagement_potential": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "viral_potential": 9 if performance_level == 'viral' else 5 if performance_level in ['good', 'moderate'] else 3,
        "satisfaction_delivery": visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 5),
        "goal_alignment": 7 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 5
    }

    return {
        # Special flag to indicate this is a raw text fallback
        "is_raw_text_fallback": True,
        "raw_analysis_text": raw_response_text,

        # Basic metadata for template compatibility
        "scores": base_scores,
        "actual_view_count": view_count,
        "performance_level": performance_level,
        "video_has_speech": has_speech,

        # Provide minimal structure to prevent template errors
        "what_this_video_is": "Analysis available in raw text format below",
        "why_it_performed": f"Performance level: {performance_level}",
        "analysis": raw_response_text,
        "viral_mechanics": "See raw analysis below",
        "hooks": [],
        "formulas": {},
        "improvements": "See raw analysis below",

        # Audio/visual metadata
        "content_type_detected": audio_type_info.get('type', 'unknown'),
        "audio_type_detected": audio_type_info.get('audio_description', 'unknown'),
        "visual_content_analysis": visual_content_analysis,
        "viral_audio_analysis": {
            "is_viral_sound": audio_type_info.get('viral_audio_check', False),
            "audio_type": audio_type_info.get('audio_description', 'unknown')
        },

        # Template compatibility
        "overall_quality": "strong" if performance_level == 'viral' else "moderate" if performance_level in ['good', 'moderate'] else "needs_work",
        "knowledge_context_used": False,
        "simple_view": {},
    }


def create_comprehensive_fallback(transcript_text, frames_summaries_text, creator_note, platform, goal, audience, has_speech, view_count, performance_level, knowledge_context, audio_type_info, visual_content_analysis):
    """Comprehensive fallback that maintains all functionality even in error cases"""

    ct_label = _readable_content_type(visual_content_analysis.get('content_type', 'general'))
    audio_label = audio_type_info.get('audio_description', 'audio elements')
    if audio_label in ('no_audio_detected', 'no_audio_stream', 'no audio stream', 'unknown'):
        audio_label = 'visual-focused content'

    # Build performance-aware analysis
    if performance_level == 'viral':
        analysis = f"""This video achieved viral success with {view_count}, demonstrating strong psychological triggers and platform optimization.

The content features {ct_label} with {audio_label}. The satisfaction score of {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 0)}/5 indicates {'high viewer satisfaction' if visual_content_analysis.get('satisfaction_analysis', {}).get('highly_satisfying') else 'room for enhancement'}.

Key success factors: Strong opening hook, clear value delivery, and satisfying payoff."""
    else:
        analysis = f"""This video shows {'strong potential' if performance_level in ['good', 'moderate'] else 'opportunities for growth'} with {view_count if view_count else 'current performance'}.

This is a {ct_label} video with {audio_label}. Satisfaction score: {visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 0)}/5.

To improve: Strengthen the opening hook, enhance the visual pacing, and ensure clear value delivery within the first 7 seconds."""
    
    # Dynamic scoring
    base_scores = {
        "hook_strength": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "promise_clarity": 7 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "retention_design": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 5,
        "engagement_potential": 8 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 4,
        "viral_potential": 9 if performance_level == 'viral' else 5 if performance_level in ['good', 'moderate'] else 3,
        "satisfaction_delivery": visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 5),
        "goal_alignment": 7 if performance_level == 'viral' else 6 if performance_level in ['good', 'moderate'] else 5
    }
    
    return {
        # New conversational fields with fallback content
        "what_this_video_is": f"This is a {ct_label} video that {'went viral' if performance_level == 'viral' else 'performed well' if performance_level in ['good', 'moderate'] else 'has growth potential'}. The video features {audio_label} and uses visual elements to deliver its message.",
        "why_it_performed": f"This video achieved {view_count if view_count else 'its current performance'} through its combination of {ct_label} visuals and {audio_label}. The opening hook and visual pacing are key performance drivers.",
        "all_hooks_identified": {
            "text_hooks": ["Text elements from video"],
            "visual_hooks": ["Visual hooks identified"],
            "verbal_hooks": ["Verbal content if present"],
            "psychological_hooks": ["Psychological triggers used"]
        },
        "replication_formula": {
            "formula_name": "The Success Formula",
            "structure": "0-3s: Hook, 3-7s: Value, 7-15s: Payoff",
            "script": "**Video Concept:** A fresh take on the same formula.\n\n**Script:**\n\n**[0:00-0:03] HOOK**\n- On screen text: \"[Hook text]\"\n- Visual: [Opening shot]\n- Audio: [Sound/voiceover]\n\n**[0:03-0:10] SETUP**\n- Visual: [Main content]\n- Audio: [Voiceover]\n\n**[Final seconds] CTA**\n- On screen text: \"[CTA]\"\n- Audio: [Closing line]",
            "script_type": "new",
            "why_it_works": "Creates curiosity and delivers satisfaction",
            "visual_requirements": "Visual elements needed"
        },
        
        "analysis": analysis,
        "viral_mechanics": f"{'Success through: ' if performance_level == 'viral' else 'To increase virality: '}Strong hooks, clear value, satisfying payoffs, and effective visual-audio integration.",
        
        "content_type_analysis": {
            "detected_type": ct_label,
            "audio_type": audio_label,
            "visual_satisfaction": visual_content_analysis.get('satisfaction_analysis', {}).get('satisfaction_score', 0),
            "narrative_structure": visual_content_analysis.get('visual_promise_delivery', {}).get('narrative_strength', 'unknown')
        },
        
        "audio_visual_analysis": {
            "audio_interpretation": audio_label,
            "visual_audio_sync": "Audio enhances visual content",
            "enhancement_effect": "Creates immersive experience",
            "satisfaction_contribution": "Adds to overall satisfaction"
        },
        
        "psychological_breakdown": {
            "emotional_triggers": ["curiosity", "satisfaction", "surprise", "completion desire"],
            "curiosity_mechanisms": ["Visual progression", "Promise of transformation", "Pattern interrupts"],
            "satisfaction_points": ["Process completion", "Visual payoffs", "Audio-visual harmony"],
            "sharing_psychology": ["Value delivery", "Emotional resonance", "Relatable content"]
        },
        
        "exact_hook_breakdown": {
            "first_frame": "0:00 - Opening visual",
            "second_moment": "0:01 - Development",
            "third_second": "0:02 - Hook establishment",
            "visual_elements": "Visual hooks present",
            "text_overlays": "Text elements if present",
            "audio_element": audio_label,
            "hook_psychology": "Creates curiosity and stops scroll",
            "hook_score": base_scores["hook_strength"],
            "hook_reasoning": "Based on performance and content type"
        },

        "timing_mastery": {
            "0-1s": "Opening visual hook",
            "1-3s": "Hook development and curiosity creation",
            "3-7s": "Value reveal and engagement building",
            "7-15s": "Core content delivery",
            "15s+": "Payoff and satisfaction delivery"
        },
        
        "scores": base_scores,
        "hooks": [
            f"Start with strongest visual element from the {ct_label}",
            "Create immediate curiosity with incomplete visual",
            "Use pattern interrupt in first second",
            "Leverage audio-visual pairing for immersion",
            "Promise clear transformation or satisfaction"
        ],
        
        "formulas": {
            "viral_formula": "Hook → Curiosity → Development → Payoff → Share trigger",
            "hook_formula": "Visual interrupt + Audio cue + Promise",
            "satisfaction_formula": "Setup → Process → Transformation → Completion",
            "audio_visual_formula": "Sync audio to visual transitions for maximum impact",
            "platform_formula": f"{platform.capitalize()}: Fast pace + Clear value + Shareable moment"
        },
        
        "improvement_opportunities": f"{'Refine' if performance_level == 'viral' else 'Enhance'} hooks, improve audio-visual sync, optimize pacing",
        "improvements": f"To improve: {'Refine' if performance_level == 'viral' else 'Strengthen'} the opening hook, enhance satisfaction points, optimize for {platform}",
        "performance_prediction": f"{'Continued success with refinements' if performance_level == 'viral' else 'Significant growth potential with optimizations'}",
        
        "knowledge_patterns_applied": ["Hook optimization", "Satisfaction delivery", "Audio-visual integration"],
        "replication_framework": {
            "core_principles": "Strong hooks, satisfaction delivery, audio-visual harmony",
            "adaptation_guide": "Maintain psychological triggers while adapting content",
            "success_factors": "First 3 seconds, satisfaction points, completion",
            "common_mistakes": "Weak hooks, poor audio sync, unclear payoffs"
        },
        
        # Compatibility fields
        "content_type_detected": ct_label,
        "audio_type_detected": audio_label,
        "visual_content_analysis": visual_content_analysis,
        "performance_analysis": f"Performance analysis based on {view_count if view_count else 'current metrics'}",
        "video_type_analysis": f"Analysis of {ct_label} content",
        "engagement_psychology": "Engagement through curiosity, satisfaction, and value",
        "strengths": "Content creation and platform understanding",
        "improvement_areas": "Hook optimization and pacing refinement",
        "timing_breakdown": "0-1s: Hook\n1-3s: Development\n3-7s: Value\n7-15s: Core\n15s+: Payoff",
        
        # Individual formula components
        "basic_formula": "Hook → Curiosity → Value → Payoff",
        "timing_formula": "0-1s: Stop scroll, 1-3s: Build curiosity, 3-7s: Show value",
        "visual_formula": "Visual hook → Process → Transformation",
        "psychology_formula": "Attention → Interest → Desire → Satisfaction",
        "hook_formula": "Pattern interrupt + Promise + Visual interest",
        
        "viral_audio_analysis": {
            "is_viral_sound": audio_type_info.get('viral_audio_check', False),
            "audio_type": audio_label,
            "audio_psychology": "Audio enhances viewer experience"
        },
        
        # Template fields
        "formula": "Hook → Development → Payoff",
        "template_formula": f"{platform} optimization formula",
        "knowledge_insights": "Apply proven patterns for success",
        
        # Meta
        "knowledge_context_used": bool(knowledge_context and len(knowledge_context) > 100),
        "overall_quality": "strong" if performance_level == 'viral' else "moderate" if performance_level in ['good', 'moderate'] else "needs_work",
        "video_has_speech": has_speech,
        "actual_view_count": view_count,
        "performance_level": performance_level,
        "simple_view": {},
    }


def prepare_template_variables(gpt_result, transcript_data, frames_summaries_text, form_data, gallery_data_urls, frame_paths, frames_dir, knowledge_citations, knowledge_context, comment_insights=None, metadata=None):
    """Prepare all template variables with safe defaults"""

    # Debug: Check what gpt_result contains
    print(f"[TEMPLATE_PREP] gpt_result keys: {list(gpt_result.keys())[:20]}")  # First 20 keys
    print(f"[TEMPLATE_PREP] Has replication_formula: {'replication_formula' in gpt_result}")
    print(f"[TEMPLATE_PREP] Has scores: {'scores' in gpt_result}")
    print(f"[TEMPLATE_PREP] Has what_this_video_is: {'what_this_video_is' in gpt_result}")
    print(f"[TEMPLATE_PREP] Has comment_insights: {comment_insights is not None}")
    print(f"[TEMPLATE_PREP] Has metadata: {metadata is not None}")

    # Merge metadata fields if available
    metadata = metadata or {}

    template_vars = {
        # Form data
        'tiktok_url': form_data.get('tiktok_url', ''),
        'creator_note': form_data.get('creator_note', ''),
        'view_count': form_data.get('view_count', ''),
        'platform': form_data.get('platform', 'tiktok'),
        'target_duration': form_data.get('target_duration', '30'),
        'goal': form_data.get('goal', 'viral_reach'),
        'tone': form_data.get('tone', 'confident, friendly'),
        'audience': form_data.get('audience', 'creators and small business owners'),
        'strategy': form_data.get('strategy', 'smart'),
        'frames_per_minute': int(form_data.get('frames_per_minute', 24)),
        'cap': int(form_data.get('cap', 60)),
        'scene_threshold': float(form_data.get('scene_threshold', 0.24)),
        'niche': form_data.get('niche', 'general'),  # For pattern matching

        # New conversational fields
        'what_this_video_is': gpt_result.get('what_this_video_is', ''),
        'why_it_performed': gpt_result.get('why_it_performed', ''),
        'performance_section_type': gpt_result.get('performance_section_type', 'performed'),
        'all_hooks_identified': gpt_result.get('all_hooks_identified', {}),
        'replication_formula': gpt_result.get('replication_formula', {}),
        'replication_section_type': gpt_result.get('replication_section_type', 'replication'),
        'improvements': gpt_result.get('improvements', gpt_result.get('improvement_opportunities', '')),
        'content_goal': gpt_result.get('content_goal', {}),
        'performance_classification': gpt_result.get('performance_classification', {}),
        'simple_view': gpt_result.get('simple_view', {}),
        
        # Frame and file data
        'vision_model_used': form_data.get('vision_model_used', 'frames'),
        'frames_count': len(frame_paths) if frame_paths else 0,
        'frame_gallery': gallery_data_urls if gallery_data_urls else [],
        'frames_dir': frames_dir if frames_dir else "",
        'frame_paths': frame_paths if frame_paths else [],
        'video_thumbnail': gallery_data_urls[0] if gallery_data_urls else None,  # First frame as thumbnail
        
        # Knowledge data
        'knowledge_citations': knowledge_citations if knowledge_citations else [],
        'knowledge_context': knowledge_context if knowledge_context else "",
        
        # Core analysis results
        'analysis': gpt_result.get('analysis', 'Analysis not available'),
        'hooks': gpt_result.get('hooks', []),
        'scores': gpt_result.get('scores', {}),
        'strengths': gpt_result.get('strengths', ''),
        'improvement_areas': gpt_result.get('improvement_areas', ''),
        'improvement_opportunities': gpt_result.get('improvement_opportunities', ''),
        
        # Timing and formulas
        'timing_breakdown': gpt_result.get('timing_breakdown', ''),
        'timing_mastery': gpt_result.get('timing_mastery', {}),
        'formula': gpt_result.get('formula', gpt_result.get('basic_formula', '')),
        'basic_formula': gpt_result.get('basic_formula', ''),
        'timing_formula': gpt_result.get('timing_formula', ''),
        'template_formula': gpt_result.get('template_formula', gpt_result.get('visual_formula', '')),
        'psychology_formula': gpt_result.get('psychology_formula', ''),
        'hook_formula': gpt_result.get('hook_formula', ''),
        'formulas': gpt_result.get('formulas', {}),
        
        # Transcript data
        'transcript': transcript_data.get('transcript', ''),
        'transcript_plain': _strip_transcript_timestamps(transcript_data.get('transcript', '')),
        'transcript_quality': transcript_data,
        'transcript_original': transcript_data.get('transcript', ''),
        'transcript_for_analysis': transcript_data.get('transcript', ''),
        'audio_context': transcript_data.get('audio_context', {}),
        'sound_interpretation': transcript_data.get('sound_interpretation', ''),
        'is_song_lyrics': transcript_data.get('is_song_lyrics', False),
        
        # Frame analysis
        'frame_summary': frames_summaries_text if frames_summaries_text else "",
        'frame_summaries': [block.strip() for block in frames_summaries_text.split('\n\n') if block.strip()] if frames_summaries_text else [],
        
        # Enhanced analysis fields
        'visual_content_analysis': gpt_result.get('visual_content_analysis', {}),
        'content_type_analysis': gpt_result.get('content_type_analysis', {}),
        'audio_visual_analysis': gpt_result.get('audio_visual_analysis', {}),
        'viral_audio_analysis': gpt_result.get('viral_audio_analysis', {}),
        'content_analysis': gpt_result.get('content_analysis', {}),
        'psychological_breakdown': gpt_result.get('psychological_breakdown', {}),
        'replication_framework': gpt_result.get('replication_framework', {}),
        
        # Performance and predictions
        'performance_prediction': gpt_result.get('performance_prediction', ''),
        'performance_analysis': gpt_result.get('performance_analysis', ''),
        'performance_deep_dive': gpt_result.get('performance_deep_dive', ''),
        'viral_mechanics': gpt_result.get('viral_mechanics', ''),
        'follow_up_ideas': gpt_result.get('follow_up_ideas', ''),

        # Knowledge and insights
        'knowledge_insights': gpt_result.get('knowledge_insights', ''),
        'knowledge_patterns_applied': gpt_result.get('knowledge_patterns_applied', []),
        'format_fingerprint': gpt_result.get('format_fingerprint', {}),
        'format_match': gpt_result.get('format_match'),
        'hook_mechanisms': gpt_result.get('hook_mechanisms', {}),
        'hook_intelligence': gpt_result.get('hook_intelligence', []),

        # Video type and hook analysis
        'video_type_analysis': gpt_result.get('video_type_analysis', ''),
        'exact_hook_breakdown': gpt_result.get('exact_hook_breakdown', {}),
        'visual_hook': gpt_result.get('visual_hook', ''),
        'text_hook': gpt_result.get('text_hook', ''),
        'verbal_hook': gpt_result.get('verbal_hook', ''),
        'why_hook_works': gpt_result.get('why_hook_works', ''),
        
        # Compatibility fields
        'gpt_response': gpt_result.get('analysis', ''),
        'engagement_psychology': gpt_result.get('engagement_psychology', ''),
        
        # Meta information
        'knowledge_context_used': gpt_result.get('knowledge_context_used', False),
        'overall_quality': gpt_result.get('overall_quality', 'moderate'),
        'content_type_detected': gpt_result.get('content_type_detected', ''),
        'audio_type_detected': gpt_result.get('audio_type_detected', ''),
        'actual_view_count': gpt_result.get('actual_view_count', ''),
        'performance_level': gpt_result.get('performance_level', 'unknown'),
        'video_has_speech': gpt_result.get('video_has_speech', False),

        # Raw text fallback support
        'is_raw_text_fallback': gpt_result.get('is_raw_text_fallback', False),
        'raw_analysis_text': gpt_result.get('raw_analysis_text', ''),
    }
    
    # Ensure hooks is always a list
    if isinstance(template_vars['hooks'], str):
        template_vars['hooks'] = [template_vars['hooks']]
    elif not template_vars['hooks']:
        template_vars['hooks'] = []
    
    # Ensure scores has all required fields
    required_scores = {
        "hook_strength": 5,
        "promise_clarity": 5,
        "retention_design": 5,
        "engagement_potential": 5,
        "viral_potential": 5,
        "satisfaction_delivery": 5,
        "goal_alignment": 5
    }
    
    scores = template_vars['scores']
    if not scores:
        scores = required_scores
    else:
        for key, default in required_scores.items():
            if key not in scores:
                scores[key] = default
    
    template_vars['scores'] = scores

    # Add comment insights if available
    template_vars['comment_insights'] = comment_insights if comment_insights else None

    # Add metadata fields (from extract_video_metadata)
    if metadata:
        template_vars['video_title'] = metadata.get('title', '')
        template_vars['creator'] = metadata.get('creator', metadata.get('uploader', ''))
        template_vars['like_count'] = metadata.get('like_count', 0)
        template_vars['comment_count'] = metadata.get('comment_count', 0)
        template_vars['share_count'] = metadata.get('repost_count', 0)  # TikTok calls it repost_count
        template_vars['save_count'] = metadata.get('save_count', 0)
        template_vars['video_description'] = metadata.get('description', '')
        template_vars['hashtags'] = metadata.get('hashtags', [])
        template_vars['duration'] = metadata.get('duration', 0)
        template_vars['music_info'] = metadata.get('track', '')
        template_vars['music_artist'] = metadata.get('artist', '')
        template_vars['audio_type'] = 'original' if 'original sound' in (metadata.get('track', '') or '').lower() else 'trending_sound'
        template_vars['metadata'] = metadata  # Keep full metadata object for compatibility

    # Extract simple hook and loop text for history display
    exact_hook = gpt_result.get('exact_hook_breakdown', {})
    template_vars['hook'] = ' | '.join(filter(None, [
        exact_hook.get('visual_elements', ''),
        exact_hook.get('text_overlays', ''),
        exact_hook.get('audio_element', '')
    ])) or gpt_result.get('hook', '')

    template_vars['loop'] = gpt_result.get('loop_potential', {}).get('mechanism', '') or gpt_result.get('loop', '')

    # Debug: Check what template_vars has
    print(f"[TEMPLATE_PREP] Returning template_vars with replication_formula: {'replication_formula' in template_vars}")
    print(f"[TEMPLATE_PREP] Returning template_vars with scores: {'scores' in template_vars}")
    if 'replication_formula' in template_vars:
        print(f"[TEMPLATE_PREP] replication_formula type: {type(template_vars['replication_formula'])}")
        print(f"[TEMPLATE_PREP] replication_formula value: {template_vars['replication_formula']}")

    return template_vars


# ==============================
# FLASK ROUTES
# ==============================

@app.route("/", methods=["GET"])
def index():
    if current_user and current_user.is_authenticated:
        processing_analysis = get_user_processing_analysis(current_user.id)
        if processing_analysis:
            age_minutes = (_time.time() - processing_analysis.created_at.timestamp()) / 60 if processing_analysis.created_at else 999
            if age_minutes < 15:
                return render_template("progress.html",
                    form_data=None,
                    analysis_id=processing_analysis.id,
                    video_url=processing_analysis.video_url
                )
            else:
                fail_analysis(processing_analysis.id, "Expired: processing took too long")
                analysis_progress.pop(processing_analysis.id, None)
    return render_template("index.html")


@app.route("/analyze_async", methods=["POST"])
@login_required
def analyze_async():
    form_data = request.form.to_dict()

    # Check for existing in-progress analysis
    processing_analysis = get_user_processing_analysis(current_user.id)
    if processing_analysis:
        age_minutes = (_time.time() - processing_analysis.created_at.timestamp()) / 60 if processing_analysis.created_at else 999
        if age_minutes < 15:
            return render_template("progress.html",
                form_data=None,
                analysis_id=processing_analysis.id,
                video_url=processing_analysis.video_url
            )
        else:
            fail_analysis(processing_analysis.id, "Expired: processing took too long")
            analysis_progress.pop(processing_analysis.id, None)

    # Check if this is a re-analysis of the same video
    tiktok_url = form_data.get('tiktok_url', '')
    normalized = normalize_video_url(tiktok_url) if tiktok_url else ''
    prior_exists = bool(normalized and Analysis.query.filter_by(
        user_id=current_user.id, video_url=normalized, status='completed'
    ).first())

    # Create a processing record (marks prior analysis as 'replaced' if exists)
    processing_record = create_processing_analysis(current_user.id, tiktok_url)
    analysis_id = processing_record.id if processing_record else None

    return render_template("progress.html", form_data=form_data, analysis_id=analysis_id,
                           is_reanalysis=prior_exists)


@app.route("/process", methods=["POST"])
@login_required
def process():
    """Kick off analysis in a background thread and return immediately."""
    form_data = {
        'tiktok_url': request.form.get("tiktok_url", "").strip(),
        'view_count': request.form.get("view_count", "").strip(),
        'creator_note': request.form.get("creator_note", "").strip(),
        'strategy': request.form.get("strategy", "smart").strip(),
        'frames_per_minute': request.form.get("frames_per_minute", "24"),
        'cap': request.form.get("cap", "40"),
        'scene_threshold': request.form.get("scene_threshold", "0.24"),
        'platform': request.form.get("platform", "tiktok").strip(),
        'target_duration': request.form.get("target_duration", "30").strip(),
        'goal': request.form.get("goal", "viral_reach").strip(),
        'tone': request.form.get("tone", "confident, friendly").strip(),
        'audience': request.form.get("audience", "creators and small business owners").strip(),
        'analysis_depth': request.form.get("analysis_depth", "standard").strip(),
        'force_refresh': request.form.get('force_refresh', 'false').lower() == 'true',
        'results_speed': request.form.get('results_speed', 'standard').strip(),
        'vision_model': request.form.get('vision_model', 'auto').strip(),
        'analysis_model': request.form.get('analysis_model', 'sonnet').strip(),
    }
    user_id = current_user.id

    # FIND OR CREATE PROCESSING RECORD
    current_analysis_id = None
    processing_analysis = get_user_processing_analysis(user_id)
    if processing_analysis:
        age_minutes = (_time.time() - processing_analysis.created_at.timestamp()) / 60 if processing_analysis.created_at else 999
        if age_minutes < 15:
            current_analysis_id = processing_analysis.id
            print(f"[INFO] Using existing processing record {current_analysis_id}")
        else:
            print(f"[INFO] Expiring stale processing analysis {processing_analysis.id} ({age_minutes:.0f}m old)")
            fail_analysis(processing_analysis.id, "Expired: processing took too long")
            analysis_progress.pop(processing_analysis.id, None)

    if not current_analysis_id:
        processing_record = create_processing_analysis(user_id, form_data['tiktok_url'])
        if processing_record:
            current_analysis_id = processing_record.id

    # Guard against duplicate submissions — if this analysis is already running, don't spawn another thread
    existing_progress = analysis_progress.get(current_analysis_id)
    if existing_progress and existing_progress.get('stage') not in (None, 'starting', 'failed'):
        print(f"[INFO] Analysis {current_analysis_id} already in progress (stage: {existing_progress.get('stage')}), skipping duplicate")
        return jsonify({'started': True, 'analysis_id': current_analysis_id, 'already_running': True})

    update_progress(current_analysis_id, 'starting', 'Initializing analysis...', 0)

    thread = threading.Thread(
        target=_run_analysis_background,
        args=(form_data, user_id, current_analysis_id),
        daemon=True
    )
    thread.start()

    return jsonify({'started': True, 'analysis_id': current_analysis_id})


@app.route("/analyze_upload", methods=["POST"])
@login_required
def analyze_upload():
    """Handle video file upload and redirect to progress page."""
    from werkzeug.utils import secure_filename

    file = request.files.get('video_file')
    if not file or file.filename == '':
        return "No file selected", 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}", 400

    safe_name = secure_filename(f"upload_{int(_time.time())}_{file.filename}")
    upload_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(upload_path)
    print(f"[UPLOAD] Saved file: {upload_path} ({os.path.getsize(upload_path)} bytes)")

    form_data = {
        'tiktok_url': '',
        'uploaded_file': upload_path,
        'uploaded_filename': file.filename,
        'view_count': request.form.get("view_count", "").strip(),
        'creator_note': request.form.get("creator_note", "").strip(),
        'strategy': request.form.get("strategy", "smart").strip(),
        'frames_per_minute': request.form.get("frames_per_minute", "24"),
        'cap': request.form.get("cap", "40"),
        'scene_threshold': request.form.get("scene_threshold", "0.24"),
        'platform': request.form.get("platform", "tiktok").strip(),
        'target_duration': request.form.get("target_duration", "30").strip(),
        'goal': request.form.get("goal", "viral_reach").strip(),
        'tone': request.form.get("tone", "confident, friendly").strip(),
        'audience': request.form.get("audience", "creators and small business owners").strip(),
        'analysis_depth': request.form.get("analysis_depth", "standard").strip(),
        'force_refresh': False,
        'results_speed': request.form.get('results_speed', 'standard').strip(),
        'vision_model': request.form.get('vision_model', 'auto').strip(),
        'analysis_model': request.form.get('analysis_model', 'sonnet').strip(),
        'is_upload': True,
    }

    processing_record = create_processing_analysis(current_user.id, f"upload://{file.filename}")
    analysis_id = processing_record.id if processing_record else None

    return render_template("progress.html", form_data=form_data, analysis_id=analysis_id, video_url=f"upload://{file.filename}")


@app.route("/process_upload", methods=["POST"])
@login_required
def process_upload():
    """Kick off analysis for an uploaded video file."""
    form_data = request.get_json() or {}

    user_id = current_user.id

    current_analysis_id = None
    processing_analysis = get_user_processing_analysis(user_id)
    if processing_analysis:
        age_minutes = (_time.time() - processing_analysis.created_at.timestamp()) / 60 if processing_analysis.created_at else 999
        if age_minutes < 15:
            current_analysis_id = processing_analysis.id
        else:
            fail_analysis(processing_analysis.id, "Expired: processing took too long")
            analysis_progress.pop(processing_analysis.id, None)

    if not current_analysis_id:
        processing_record = create_processing_analysis(user_id, form_data.get('uploaded_filename', 'upload'))
        if processing_record:
            current_analysis_id = processing_record.id

    existing_progress = analysis_progress.get(current_analysis_id)
    if existing_progress and existing_progress.get('stage') not in (None, 'starting', 'failed'):
        print(f"[INFO] Upload analysis {current_analysis_id} already in progress, skipping duplicate")
        return jsonify({'started': True, 'analysis_id': current_analysis_id, 'already_running': True})

    update_progress(current_analysis_id, 'starting', 'Initializing upload analysis...', 0)

    thread = threading.Thread(
        target=_run_analysis_background,
        args=(form_data, user_id, current_analysis_id),
        daemon=True
    )
    thread.start()

    return jsonify({'started': True, 'analysis_id': current_analysis_id})


def _run_analysis_background(form_data, user_id, current_analysis_id):
    """Run the full analysis pipeline in a background thread."""
    ctx = app.app_context()
    ctx.push()
    is_upload = form_data.get('is_upload', False)
    try:
        start_time = _time.time()

        # 1. CHECK CACHE FIRST (skip for uploads)
        force_refresh = form_data.get('force_refresh', False)
        if not force_refresh and not is_upload:
            cached_result = cache.get_cached_analysis(form_data['tiktok_url'])
            if cached_result:
                print(f"[CACHE HIT] Returning cached analysis")

                # Generate cache key for PDF even for cached results
                try:
                    cache_key = hashlib.md5(
                        f"{form_data['tiktok_url']}{_time.time()}".encode()
                    ).hexdigest()[:16]

                    metadata = cached_result.get('metadata', {})
                    video_title = metadata.get('title', 'analysis') if metadata else 'analysis'

                    pdf_cache[cache_key] = {
                        'template_vars': cached_result,
                        'video_title': video_title,
                        'timestamp': _time.time()
                    }

                    cached_result['pdf_cache_key'] = cache_key
                    print(f"[PDF CACHE] Cached result stored for PDF with key: {cache_key}")
                except Exception as e:
                    print(f"[WARNING] Failed to cache PDF data for cached result: {e}")

                # Complete the processing record so it doesn't stay stale
                if current_analysis_id:
                    video_title = cached_result.get('video_title', cached_result.get('metadata', {}).get('title', 'analysis'))
                    thumbnail_url = cached_result.get('frame_gallery', [None])[0] if cached_result.get('frame_gallery') else None
                    complete_analysis(current_analysis_id, video_title, thumbnail_url, cached_result, cache_key)
                    analysis_progress.pop(current_analysis_id, None)
                return

        # 2. EXTRACT METADATA AUTOMATICALLY (includes saves!)
        metadata = None
        if is_upload:
            print(f"[UPLOAD] Analyzing uploaded file: {form_data.get('uploaded_filename', 'unknown')}")
            update_progress(current_analysis_id, 'downloading', 'Preparing uploaded video...', 5)
            metadata = {}
        else:
            print("[INFO] Auto-extracting video metadata with save counts...")
            update_progress(current_analysis_id, 'downloading', 'Fetching video metadata...', 5)
            metadata = extract_video_metadata(form_data['tiktok_url'])

        # Send metadata preview to progress tracker as soon as it's available
        if metadata:
            def _fmt_count(n):
                if not n: return '0'
                if n >= 1_000_000: return f'{n/1_000_000:.1f}M'
                if n >= 1_000: return f'{n/1_000:.0f}K'
                return f'{n:,}'

            update_progress(current_analysis_id, 'downloading', 'Metadata loaded!', 8, preview_data={
                'metadata': {
                    'title': metadata.get('title', ''),
                    'creator': metadata.get('creator', metadata.get('uploader', '')),
                    'description': metadata.get('description', ''),
                    'hashtags': metadata.get('hashtags', []),
                    'views': _fmt_count(metadata.get('view_count')),
                    'likes': _fmt_count(metadata.get('like_count')),
                    'comments': _fmt_count(metadata.get('comment_count')),
                    'shares': _fmt_count(metadata.get('repost_count')),
                    'saves': _fmt_count(metadata.get('save_count')),
                    'duration': metadata.get('duration', 0),
                    'music': metadata.get('track', metadata.get('music', '')),
                }
            })

        # Initialize view_count and performance_level from metadata
        view_count = None
        performance_level = 'unknown'
        if is_upload:
            performance_level = 'draft'
            print("[UPLOAD] Performance level set to 'draft' (pre-publish analysis)")

        if metadata.get('view_count') and metadata['view_count'] > 0:
            # Use auto-detected metadata
            view_count_raw = metadata['view_count']
            if view_count_raw >= 1000000:
                view_count = f"{view_count_raw/1000000:.1f}M"
                performance_level = 'viral'
            elif view_count_raw >= 1000:
                view_count = f"{view_count_raw/1000:.0f}k"
                performance_level = metadata.get('performance_level', 'moderate')
            else:
                view_count = f"{view_count_raw} views"
                performance_level = metadata.get('performance_level', 'low')

            print(f"[AUTO-DETECTED] Uploader: {metadata.get('uploader', 'Unknown')}")
            if metadata.get('track'):
                print(f"[AUTO-DETECTED] Track: {metadata.get('track')} by {metadata.get('artist', 'Unknown')}")
            print(f"[AUTO-DETECTED] Views: {view_count}")
            print(f"[AUTO-DETECTED] Likes: {metadata.get('like_count', 0):,}")
            print(f"[AUTO-DETECTED] Reposts: {metadata.get('repost_count', 0):,} ({metadata.get('engagement_metrics', {}).get('repost_rate', 0)}%)")
            print(f"[AUTO-DETECTED] Engagement: {metadata.get('engagement_metrics', {}).get('total_engagement_rate', 0)}%")

            # Add repost insights to creator note (high reposts = viral potential)
            repost_rate = metadata.get('engagement_metrics', {}).get('repost_rate', 0)
            if repost_rate > 2.0:
                form_data['creator_note'] += f" | HIGH REPOST RATE: {repost_rate:.1f}% - Strong shareability"
        else:
            # Fallback to manual parsing if auto-extraction fails
            print("[WARNING] Auto-extraction failed, trying manual parsing")

        # If auto-detection failed, try manual parsing as fallback
        view_count_input = form_data.get('view_count', '') or form_data.get('creator_note', '')

        if not view_count and view_count_input:
            # Extract numbers with units (fixed regex to handle commas)
            import re
            
            # First, clean the input and look for patterns
            clean_input = view_count_input.lower().replace(',', '').strip()
            
            # Updated regex to handle various formats
            patterns = re.findall(r'(\d+\.?\d*)\s*(k|m|thousand|million|views)?', clean_input)
            
            if patterns:
                for pattern in patterns:
                    try:
                        number = float(pattern[0])
                        unit = pattern[1] if len(pattern) > 1 else ''
                        
                        print(f"[DEBUG] Parsed: number={number}, unit='{unit}' from input '{view_count_input}'")
                        
                        if unit in ['k', 'thousand']:
                            view_count = f"{number}k"
                            if number >= 500:
                                performance_level = 'good'
                            elif number >= 100:
                                performance_level = 'moderate'
                            else:
                                performance_level = 'low'
                            break
                        elif unit in ['m', 'million']:
                            view_count = f"{number}M"
                            performance_level = 'viral'
                            break
                        else:
                            # Plain number - handle both with and without 'views'
                            if number >= 1000000:
                                view_count = f"{number/1000000:.1f}M"
                                performance_level = 'viral'
                            elif number >= 1000:
                                view_count = f"{number/1000:.0f}k"
                                if number >= 500000:
                                    performance_level = 'good'
                                elif number >= 100000:
                                    performance_level = 'moderate'
                                else:
                                    performance_level = 'low'
                            else:
                                view_count = f"{int(number)} views"
                                performance_level = 'low'
                            break
                    except ValueError:
                        continue
            
        print(f"[INFO] Final parsed view count: {view_count} (Performance: {performance_level})")
        
        # Validate numeric parameters
        try:
            frames_per_minute = int(form_data['frames_per_minute'])
            cap = int(form_data['cap'])
            scene_threshold = float(form_data['scene_threshold'])
        except ValueError as e:
            print(f"[ERROR] Invalid numeric parameter: {e}")
            if current_analysis_id:
                fail_analysis(current_analysis_id, f"Invalid parameters: {e}")
                analysis_progress.pop(current_analysis_id, None)
            return

        # Apply Results Speed tier settings
        results_speed = form_data.get('results_speed', 'standard')
        if results_speed == 'transcript_only':
            cap = 1  # Just the first frame for hook context
            scene_threshold = 0.99
            form_data['strategy'] = 'uniform'
            print("[SPEED] Transcript-only mode: audio + 1 frame")
        elif results_speed == 'ultra_fast':
            cap = 1  # Only first frame for hook analysis
            scene_threshold = 0.9  # Very selective
            print("[SPEED] Ultra Fast mode: 1 frame only")
        elif results_speed == 'fast':
            cap = 20
            scene_threshold = 0.45  # More selective
            print("[SPEED] Fast mode: 20 frames max")
        elif results_speed == 'thorough':
            cap = 70
            scene_threshold = 0.24  # More sensitive motion detection
            print("[SPEED] Thorough mode: 70 frames with enhanced motion detection")
        else:  # standard
            cap = 40
            scene_threshold = 0.35
            print("[SPEED] Standard mode: 40 frames")

        tiktok_url = form_data.get('tiktok_url', '')
        uploaded_file = form_data.get('uploaded_file', '')

        if not tiktok_url and not uploaded_file:
            if current_analysis_id:
                fail_analysis(current_analysis_id, "Video URL or file upload is required")
                analysis_progress.pop(current_analysis_id, None)
            return

        video_label = form_data.get('uploaded_filename', tiktok_url) or 'uploaded video'
        print(f"[INFO] Processing: {video_label}")
        print(f"[INFO] Creator note: {form_data['creator_note']}")
        print(f"[INFO] Strategy: {form_data['strategy']}, Goal: {form_data['goal']}")
        print(f"[INFO] Results Speed: {results_speed} (cap={cap}, threshold={scene_threshold})")

        # 3. VIDEO EXTRACTION
        # Determine vision model early so we can skip expensive frame extraction for Gemini
        vision_model = form_data.get('vision_model', 'auto')
        want_gemini = False
        if vision_model == 'gemini':
            want_gemini = True
        elif vision_model == 'auto':
            try:
                from gemini_video import is_gemini_available
                want_gemini = is_gemini_available()
            except ImportError:
                want_gemini = False

        video_path = None
        if is_upload:
            video_path = uploaded_file
            if want_gemini:
                # Gemini mode: extract audio + one thumbnail frame
                print(f"[UPLOAD] Gemini mode — extracting audio only...")
                update_progress(current_analysis_id, 'extracting', 'Extracting audio (Gemini will watch the video)...', 10)
                from processing import extract_audio, extract_frames_uniform
                audio_path = extract_audio(uploaded_file)
                frames_dir = os.path.join("frames", f"gemini_{int(_time.time())}")
                os.makedirs(frames_dir, exist_ok=True)
                frame_paths = extract_frames_uniform(uploaded_file, frames_dir, frames_per_minute=4, cap=1)
                print(f"[GEMINI] Extracted audio + 1 thumbnail (skipped scene/motion detection)")
            else:
                print(f"[UPLOAD] Extracting audio and frames from uploaded file...")
                update_progress(current_analysis_id, 'extracting', 'Extracting frames from uploaded video...', 10)
                audio_path, frames_dir, frame_paths = extract_audio_and_frames_from_file(
                    uploaded_file,
                    strategy=form_data['strategy'],
                    frames_per_minute=frames_per_minute,
                    cap=cap,
                    scene_threshold=scene_threshold,
                )
        else:
            if want_gemini:
                # Gemini mode: download video, extract audio, use TikTok cover for gallery
                print("[INFO] Gemini mode — downloading video and extracting audio...")
                update_progress(current_analysis_id, 'extracting', 'Downloading video (Gemini will watch it)...', 10)
                from processing import download_video as _dl, extract_audio
                video_path = _dl(tiktok_url)
                audio_path = extract_audio(video_path)
                frames_dir = os.path.join("frames", f"gemini_{int(_time.time())}")
                os.makedirs(frames_dir, exist_ok=True)
                frame_paths = []

                # Use TikTok cover image instead of extracting frames
                thumbnail_url = metadata.get('thumbnail', '') if metadata else ''
                if thumbnail_url:
                    try:
                        import requests
                        resp = requests.get(thumbnail_url, timeout=10)
                        if resp.status_code == 200:
                            cover_path = os.path.join(frames_dir, "cover.jpg")
                            with open(cover_path, 'wb') as f:
                                f.write(resp.content)
                            frame_paths = [cover_path]
                            print(f"[GEMINI] Using TikTok cover image for gallery")
                    except Exception as e:
                        print(f"[GEMINI] Could not fetch cover image: {e}")

                if not frame_paths:
                    from processing import extract_frames_uniform
                    frame_paths = extract_frames_uniform(video_path, frames_dir, frames_per_minute=4, cap=1)

                print(f"[GEMINI] Downloaded + audio + cover image (skipped scene/motion detection)")
            else:
                print("[INFO] Extracting audio and frames...")
                update_progress(current_analysis_id, 'extracting', 'Downloading video and extracting frames...', 10)
                audio_path, frames_dir, frame_paths, video_path = enhanced_extract_audio_and_frames(
                    tiktok_url,
                    strategy=form_data['strategy'],
                    frames_per_minute=frames_per_minute,
                    cap=cap,
                    scene_threshold=scene_threshold,
                )
        print(f"[SUCCESS] Extracted {len(frame_paths)} frames")

        # Validate audio file
        if audio_path and os.path.exists(audio_path):
            audio_size = os.path.getsize(audio_path)
            print(f"[AUDIO] Audio file: {audio_path} ({audio_size} bytes)")
            if audio_size < 1024:
                print(f"[WARNING] Audio file suspiciously small ({audio_size} bytes)")
        else:
            print(f"[WARNING] Audio file missing or not extracted: {audio_path}")

        update_progress(current_analysis_id, 'extracting', f'Extracted {len(frame_paths)} frames', 20, preview_data={
            'frame_count': len(frame_paths)
        })

        # 4. PARALLEL ANALYSIS of independent components (REAL speedup!)
        print("[INFO] Starting parallel analysis of audio and frames...")
        from concurrent.futures import ThreadPoolExecutor, as_completed

        analysis_results = {
            'transcript': '',
            'frames_summaries': '',
            'gallery_urls': [],
            'audio_analysis': {'viral_sound': {'is_viral': False}}
        }

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}

            # Submit independent tasks that use different APIs/services
            if audio_path and os.path.exists(audio_path):
                update_progress(current_analysis_id, 'transcribing', 'Transcribing audio...', 25)
                futures['transcription'] = executor.submit(transcribe_audio, audio_path)
                futures['audio_analysis'] = executor.submit(enhanced_audio_analysis, audio_path)
            else:
                print("[INFO] No audio available — skipping transcription, analyzing frames only")
                update_progress(current_analysis_id, 'transcribing', 'No audio stream detected — analyzing visuals...', 25)
            # Frame analysis needs to wait for transcription for context, so we'll do it after

            # Wait for transcription first (needed for frame analysis context)
            if 'transcription' in futures:
                try:
                    basic_transcript = futures['transcription'].result(timeout=60)
                    analysis_results['transcript'] = basic_transcript
                    print(f"[PARALLEL] Transcription complete: {len(basic_transcript)} chars")
                    if basic_transcript:
                        print(f"[PARALLEL] Transcript preview: {basic_transcript[:200]}")
                    else:
                        print(f"[WARNING] Transcription returned empty string")
                    update_progress(current_analysis_id, 'transcribing', 'Transcript ready!', 28, preview_data={
                        'transcript': _strip_transcript_timestamps(basic_transcript)[:2000] if basic_transcript else None
                    })
                except Exception as e:
                    print(f"[WARNING] Transcription failed: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    basic_transcript = ""
            else:
                basic_transcript = ""

            # Now start visual analysis — either Gemini (full video) or GPT-4o (frames)
            use_gemini = want_gemini

            if use_gemini and video_path:
                update_progress(current_analysis_id, 'analyzing_frames', 'Analyzing full video with Gemini...', 30)
                print(f"[VISION] Using Gemini full-video analysis")
                form_data['vision_model_used'] = 'gemini'
                from gemini_video import analyze_video_with_gemini
                futures['frames'] = executor.submit(
                    analyze_video_with_gemini, video_path, frame_paths, basic_transcript
                )
            else:
                update_progress(current_analysis_id, 'analyzing_frames', f'Analyzing {len(frame_paths)} frames with AI vision...', 30)
                print(f"[VISION] Using GPT-4o frame analysis ({len(frame_paths)} frames)")
                form_data['vision_model_used'] = 'frames'
                futures['frames'] = executor.submit(analyze_frames_batch, frame_paths, basic_transcript)

            # Collect remaining results
            for name, future in futures.items():
                if name == 'transcription':  # Already handled
                    continue
                try:
                    if name == 'frames':
                        frames_summaries_text, gallery_data_urls = future.result(timeout=480)
                        analysis_results['frames_summaries'] = frames_summaries_text
                        analysis_results['gallery_urls'] = gallery_data_urls
                        print(f"[PARALLEL] Frame analysis complete: {len(frames_summaries_text)} chars")
                    elif name == 'audio_analysis':
                        audio_analysis = future.result(timeout=45)  # Increased for ACRCloud API
                        analysis_results['audio_analysis'] = audio_analysis
                        print(f"[PARALLEL] Audio analysis complete")

                        if audio_analysis.get('viral_sound', {}).get('is_viral'):
                            sound_info = audio_analysis['viral_sound']
                            print(f"[VIRAL SOUND] Detected: {sound_info.get('sound_name')} by {sound_info.get('artist')}")
                            form_data['creator_note'] += f" | Viral Sound: {sound_info.get('sound_name')} by {sound_info.get('artist')}"
                except Exception as e:
                    print(f"[WARNING] {name} failed: {type(e).__name__}: {e}")
                    if name == 'frames':
                        if use_gemini:
                            print(f"[VISION] Gemini failed, falling back to GPT-4o frame analysis...")
                            form_data['vision_model_used'] = 'frames'
                            update_progress(current_analysis_id, 'analyzing_frames', 'Gemini unavailable — extracting frames for GPT-4o...', 32)
                            try:
                                # Re-extract frames for GPT-4o since Gemini mode only grabbed cover image
                                if len(frame_paths) < 5 and video_path:
                                    print(f"[VISION] Only {len(frame_paths)} frames — re-extracting for GPT-4o fallback...")
                                    from processing import extract_frames_uniform
                                    fallback_dir = os.path.join("frames", f"fallback_{int(_time.time())}")
                                    os.makedirs(fallback_dir, exist_ok=True)
                                    frame_paths = extract_frames_uniform(video_path, fallback_dir, frames_per_minute=18, cap=30)
                                    print(f"[VISION] Re-extracted {len(frame_paths)} frames for fallback")

                                frames_summaries_text, gallery_data_urls = analyze_frames_batch(frame_paths, basic_transcript)
                                analysis_results['frames_summaries'] = frames_summaries_text
                                analysis_results['gallery_urls'] = gallery_data_urls
                                print(f"[VISION] GPT-4o fallback complete: {len(frames_summaries_text)} chars")
                            except Exception as fallback_err:
                                print(f"[WARNING] GPT-4o fallback also failed: {fallback_err}")
                                analysis_results['frames_summaries'] = ""
                                analysis_results['gallery_urls'] = []
                        else:
                            analysis_results['frames_summaries'] = ""
                            analysis_results['gallery_urls'] = []
                    elif name == 'audio_analysis':
                        # Provide safe fallback for audio analysis (timeout or ACRCloud slow)
                        print("[FALLBACK] Using default audio analysis (ACRCloud timeout is normal for slow networks)")
                        analysis_results['audio_analysis'] = {
                            'type': 'unknown',
                            'audio_description': 'audio elements',
                            'viral_audio_check': False,
                            'viral_sound': {'is_viral': False}
                        }

        # Extract results
        basic_transcript = analysis_results['transcript']
        frames_summaries_text = analysis_results['frames_summaries']
        gallery_data_urls = analysis_results['gallery_urls']
        audio_analysis = analysis_results['audio_analysis']

        update_progress(current_analysis_id, 'audio_context', 'Enhancing audio with visual context...', 60)

        # Enhanced audio transcription WITH visual context
        try:
            if not audio_path or not os.path.exists(audio_path):
                print("[INFO] No audio file — using visual-only analysis")
                transcript_data = {
                    'transcript': '',
                    'quality': 'no_audio',
                    'quality_reason': 'No audio stream in video',
                    'is_reliable': False,
                    'audio_context': {
                        'has_meaningful_speech': False,
                        'transcript_quality': 'no_audio',
                        'likely_sound_source': None,
                        'audio_description': 'no speech detected — visual content only',
                        'type': 'visual_only',
                    }
                }
            else:
                transcript_data = enhanced_transcribe_audio_with_context(audio_path, frames_summaries_text, metadata=metadata)
            print(f"[INFO] Audio interpretation: {transcript_data.get('audio_context', {}).get('audio_description', 'unknown')}")
            print(f"[INFO] Transcript quality: {transcript_data.get('quality', 'unknown')}")
            print(f"[INFO] Has meaningful speech: {transcript_data.get('audio_context', {}).get('has_meaningful_speech', 'N/A')}")
            print(f"[INFO] Transcript length: {len(transcript_data.get('transcript', ''))}")
            print(f"[INFO] Transcript is_reliable: {transcript_data.get('is_reliable', 'N/A')}")
            if transcript_data.get('is_song_lyrics'):
                print(f"[INFO] Song lyrics detected — track: {transcript_data.get('track_name', 'unknown')}")
            elif transcript_data.get('audio_context', {}).get('likely_sound_source'):
                print(f"[INFO] Likely sound source: {transcript_data['audio_context']['likely_sound_source']}")
        except Exception as e:
            print(f"[ERROR] Enhanced transcription error: {e}")
            # Fallback to basic transcript if enhanced analysis fails
            transcript_data = {
                'transcript': basic_transcript,
                'quality': 'basic',
                'quality_reason': str(e),
                'is_reliable': bool(basic_transcript),
                'audio_context': {}
            }

        # Get knowledge context using smart RAG retrieval
        update_progress(current_analysis_id, 'knowledge', 'Searching knowledge base for patterns...', 65)
        try:
            print("[INFO] Loading knowledge using smart RAG retrieval...")
            
            # Try smart context first
            knowledge_context, knowledge_citations = retrieve_smart_context(
                transcript=transcript_data.get('transcript', ''),
                frames=frames_summaries_text[:1000],
                creator_note=form_data['creator_note'],
                goal=form_data['goal'],
                max_chars=75000
            )
            
            if knowledge_context and len(knowledge_context) > 1000:
                print(f"[SUCCESS] Smart RAG retrieved {len(knowledge_context)} chars")
                print(f"[SUCCESS] Citations: {len(knowledge_citations)} relevant chunks")
            else:
                # Fallback to retrieve all
                print("[INFO] Smart retrieval insufficient, loading all context...")
                knowledge_context, knowledge_citations = retrieve_all_context(max_chars=100000)
                print(f"[SUCCESS] Loaded {len(knowledge_context)} chars from knowledge base")

        except Exception as e:
            print(f"[ERROR] Knowledge loading error: {e}")
            import traceback
            traceback.print_exc()

            # Minimal fallback
            knowledge_context = """
Key patterns for video analysis:
- Strong hooks create curiosity in first 3 seconds
- Front-load value and leave payoff till the end
- Use pattern interrupts to stop scrolls
- Match content to platform expectations
- Visual satisfaction drives completion
- Audio-visual synchronization enhances retention
"""
            knowledge_citations = ["Basic patterns fallback"]

        # Append curator-submitted knowledge patterns from database
        try:
            from models import KnowledgePattern
            db_patterns = KnowledgePattern.query.order_by(KnowledgePattern.created_at.desc()).all()
            if db_patterns:
                curator_knowledge = "\n\n=== CURATOR-OBSERVED PATTERNS (structural reference only) ===\n"
                curator_knowledge += "These patterns describe STRUCTURAL techniques observed in other videos. "
                curator_knowledge += "CRITICAL: These are about FORMAT and PSYCHOLOGY — not about specific products, "
                curator_knowledge += "topics, or visual elements from those other videos. Do NOT transfer specific "
                curator_knowledge += "details (product names, visual elements, topics) from these patterns to THIS video. "
                curator_knowledge += "Only apply a pattern if THIS video's structure genuinely uses the same technique. "
                curator_knowledge += "Most videos will match zero or one of these.\n\n"
                for pat in db_patterns:
                    source_note = f" (observed in: {pat.video_url})" if pat.video_url else ""
                    curator_knowledge += f"--- Pattern: {pat.pattern_summary}{source_note} ---\n"
                    if pat.key_insights:
                        for insight in pat.key_insights:
                            curator_knowledge += f"  - {insight}\n"
                    if pat.when_to_apply:
                        curator_knowledge += "  Relevant when: " + "; ".join(pat.when_to_apply) + "\n"
                    if pat.cautions:
                        curator_knowledge += "  Cautions: " + "; ".join(pat.cautions) + "\n"
                    curator_knowledge += "\n"
                knowledge_context += curator_knowledge
                print(f"[KNOWLEDGE] Appended {len(db_patterns)} curator patterns from DB ({len(curator_knowledge)} chars)")
        except Exception as e:
            print(f"[WARNING] Could not load curator patterns from DB: {e}")

        # Inject accumulated hook formulas from prior analyses
        try:
            hook_formula_context = retrieve_hook_formulas_for_context(
                goal_type=form_data.get('goal', ''),
                content_format=None,
                limit=20,
            )
            if hook_formula_context:
                knowledge_context += hook_formula_context
                print(f"[KNOWLEDGE] Appended hook formula library ({len(hook_formula_context)} chars)")
        except Exception as e:
            print(f"[WARNING] Could not load hook formulas from DB: {e}")

        # Fetch and analyze comments (optional, skip for uploads)
        update_progress(current_analysis_id, 'comments', 'Fetching and analyzing comments...', 70)
        comment_insights = None
        if is_upload:
            print("[COMMENTS] Skipping comment fetch for uploaded video (no URL)")
            update_progress(current_analysis_id, 'comments', 'No comments for uploaded video', 72)
        try:
            if is_upload:
                raise Exception("skip")
            print("[COMMENTS] Attempting to fetch comments...")
            from comment_fetcher import CommentFetcher
            from comment_analyzer import CommentAnalyzer

            fetcher = CommentFetcher()
            comments = fetcher.fetch_comments(
                video_url=form_data['tiktok_url'],
                max_comments=100,
                platform=form_data['platform']
            )

            if comments:
                print(f"[COMMENTS] Analyzing {len(comments)} comments...")
                analyzer = CommentAnalyzer()
                comment_analysis = analyzer.analyze_comments(
                    comments=comments,
                    video_transcript=transcript_data.get('transcript', ''),
                    frame_analysis=frames_summaries_text
                )

                # Extract key insights for main analysis
                top_raw_comments = sorted(
                    comments,
                    key=lambda c: int(c.get('likes', 0)),
                    reverse=True
                )[:30]
                comment_insights = {
                    'total_comments': comment_analysis.get('total_comments', 0),
                    'categorization': comment_analysis.get('categorization', {}),
                    'consensus_patterns': comment_analysis.get('consensus_patterns', []),
                    'ai_insights': comment_analysis.get('ai_insights', ''),
                    'timestamp_mentions': comment_analysis.get('timestamp_mentions', []),
                    'emotion_analysis': comment_analysis.get('emotion_analysis', {}),
                    'top_comments': [{'text': c.get('text', ''), 'likes': int(c.get('likes', 0))} for c in top_raw_comments if c.get('text', '').strip()]
                }

                print(f"[COMMENTS] Analysis complete: {comment_insights['total_comments']} comments")
                print(f"[COMMENTS] Consensus patterns found: {len(comment_insights['consensus_patterns'])}")

                # Send top comments preview
                top_patterns = comment_insights.get('consensus_patterns', [])[:3]
                update_progress(current_analysis_id, 'comments', f'Analyzed {comment_insights["total_comments"]} comments', 72, preview_data={
                    'comments': {
                        'total': comment_insights['total_comments'],
                        'top_patterns': [{'theme': p.get('theme', ''), 'mentions': p.get('mentions', 0), 'example': p.get('example_comment', '')} for p in top_patterns],
                        'emotions': comment_insights.get('emotion_analysis', {})
                    }
                })
            else:
                print("[COMMENTS] No comments fetched (API may be unavailable)")

        except Exception as e:
            print(f"[COMMENTS] Comment fetching failed (non-critical): {e}")
            # Don't fail the whole analysis if comments fail
            comment_insights = None

        # Check if user only wants extraction (no AI analysis)
        if form_data.get('analysis_depth') == 'extraction_only':
            print("[INFO] Extraction-only mode: Skipping AI analysis")
            # Create minimal result with just extraction data
            gpt_result = {
                'extraction_only': True,
                'transcript_quality': transcript_data,
                'actual_view_count': view_count,
                'performance_level': performance_level,
                'metadata': metadata,
                'audio_analysis': audio_analysis,
            }
        else:
            # Format matching happens post-analysis when the full fingerprint is available
            update_progress(current_analysis_id, 'deep_analysis', 'Preparing analysis...', 73)
            format_match_context = None

            # Classify video performance before analysis
            perf_classification = None
            successful_refs = None
            try:
                perf_classification = classify_video_performance(
                    metadata, user_id,
                    creator_note=form_data.get('creator_note', ''),
                    goal=form_data.get('goal', 'viral_reach'),
                )
                if perf_classification.get('classification') in ('underperforming', 'mixed'):
                    successful_refs = retrieve_successful_references(
                        user_id,
                        goal=form_data.get('goal'),
                        exclude_analysis_id=current_analysis_id,
                    )
            except Exception as e:
                print(f"[PERF CLASSIFY] Error: {e}")

            # Auto-detect product sales goal
            detected_goal = detect_product_sales_goal(
                metadata,
                creator_note=form_data.get('creator_note', ''),
                user_goal=form_data.get('goal', 'viral_reach')
            )
            if detected_goal:
                form_data['goal'] = detected_goal
                print(f"[GOAL] Auto-detected goal: {detected_goal}")

            # Run comprehensive analysis with metadata and audio insights
            update_progress(current_analysis_id, 'deep_analysis', 'Running deep psychological analysis...', 75)
            try:
                gpt_result = run_main_analysis(
                    transcript_data.get('transcript', ''),
                    frames_summaries_text,
                    form_data['creator_note'],
                    form_data['platform'],
                    form_data['target_duration'],
                    form_data['goal'],
                    form_data['tone'],
                    form_data['audience'],
                    knowledge_context,
                    view_count,
                    performance_level,
                    metadata=metadata,
                    audio_insights=audio_analysis,
                    analysis_depth=form_data.get('analysis_depth', 'standard'),
                    comment_insights=comment_insights,
                    format_match_context=format_match_context,
                    performance_classification=perf_classification,
                    successful_references=successful_refs,
                    analysis_model=form_data.get('analysis_model', 'sonnet'),
                )

                # Post-analysis format match: now that we have the full fingerprint,
                # find matches if the pre-analysis match didn't find one
                if not format_match_context and gpt_result.get('format_fingerprint'):
                    try:
                        post_match = find_format_matches(
                            gpt_result['format_fingerprint'],
                            user_id=user_id,
                            exclude_analysis_id=current_analysis_id
                        )
                        if post_match:
                            gpt_result['format_match'] = {
                                'reference_video': f"{post_match['video_title']} (Analysis #{post_match['analysis_id']})",
                                'similarity': post_match.get('similarity_description', 'Similar format'),
                                'ref_views': post_match.get('view_count', 'unknown'),
                                'ref_what': post_match.get('what_this_video_is', ''),
                                'ref_why': post_match.get('why_it_performed', ''),
                                'ref_scores': post_match.get('scores', {}),
                                'ref_analysis_id': post_match['analysis_id'],
                                'match_score': post_match['score'],
                            }
                            print(f"[FORMAT MATCH] Post-analysis match found: #{post_match['analysis_id']} "
                                  f"— {post_match.get('similarity_description', '')}")
                    except Exception as e:
                        print(f"[FORMAT MATCH] Post-match error: {e}")

                # Hook intelligence: retrieve patterns from similar formats
                if gpt_result.get('format_fingerprint'):
                    try:
                        hook_intel = retrieve_hook_intelligence(
                            gpt_result['format_fingerprint'],
                            content_type=gpt_result.get('content_type', ''),
                            exclude_analysis_id=current_analysis_id,
                        )
                        if hook_intel:
                            gpt_result['hook_intelligence'] = hook_intel
                            print(f"[HOOK INTELLIGENCE] Retrieved {len(hook_intel)} matching patterns")
                    except Exception as e:
                        print(f"[HOOK INTELLIGENCE] Retrieval error: {e}")

                # Add transcript quality info, view data, and new metrics
                gpt_result['transcript_quality'] = transcript_data
                gpt_result['actual_view_count'] = view_count
                gpt_result['performance_level'] = performance_level
                gpt_result['metadata'] = metadata
                gpt_result['audio_analysis'] = audio_analysis
                gpt_result['save_insights'] = analyze_save_metrics(metadata) if metadata else {}
                gpt_result['performance_classification'] = perf_classification or {}
                gpt_result['successful_references'] = successful_refs or []

                print("[SUCCESS] Analysis complete")
                print(f"[INFO] Content type: {gpt_result.get('content_type_detected', 'unknown')}")
                print(f"[INFO] Audio type: {gpt_result.get('audio_type_detected', 'unknown')}")
                print(f"[INFO] Performance level: {gpt_result.get('performance_level', 'unknown')}")

                # Debug: Check gpt_result has new fields
                print(f"[DEBUG] gpt_result has replication_formula: {'replication_formula' in gpt_result}")
                print(f"[DEBUG] gpt_result has scores: {'scores' in gpt_result}")
                print(f"[DEBUG] gpt_result has what_this_video_is: {'what_this_video_is' in gpt_result}")
                if 'replication_formula' in gpt_result:
                    print(f"[DEBUG] replication_formula type: {type(gpt_result['replication_formula'])}")
                    print(f"[DEBUG] replication_formula keys: {list(gpt_result['replication_formula'].keys()) if isinstance(gpt_result['replication_formula'], dict) else 'not a dict'}")

            except Exception as e:
                print(f"[ERROR] Analysis error: {e}")
                import traceback
                traceback.print_exc()

                # IMPORTANT: Try to salvage the analysis even if JSON parsing failed
                # Claude might have returned valid analysis text that we can still use
                print("[RECOVERY] Attempting to salvage analysis from error...")

                # Use comprehensive fallback - ensures user ALWAYS gets results
                audio_context = transcript_data.get('audio_context', {})
                visual_analysis = create_visual_content_description(frames_summaries_text, audio_context)

                has_speech = audio_context.get('has_meaningful_speech', False)

                gpt_result = create_comprehensive_fallback(
                    transcript_data.get('transcript', ''),
                    frames_summaries_text,
                    form_data['creator_note'],
                    form_data['platform'],
                    form_data['goal'],
                    form_data['audience'],
                    has_speech,
                    view_count,
                    performance_level,
                    knowledge_context,
                    audio_context,
                    visual_analysis
                )

                # Add a warning flag so template can show this was a fallback
                gpt_result['is_fallback'] = True
                gpt_result['fallback_reason'] = str(e)[:200]
                print("[RECOVERY] Fallback analysis generated successfully")

        update_progress(current_analysis_id, 'finalizing', 'Preparing your personalized report...', 90)

        # Prepare template variables
        try:
            template_vars = prepare_template_variables(
                gpt_result,
                transcript_data,
                frames_summaries_text,
                form_data,
                gallery_data_urls,
                frame_paths,
                frames_dir,
                knowledge_citations,
                knowledge_context,
                comment_insights,  # Pass comment analysis data
                metadata  # Pass video metadata (title, creator, likes, etc.)
            )
            if is_upload:
                template_vars['is_upload'] = True
                template_vars['uploaded_filename'] = form_data.get('uploaded_filename', 'Uploaded Video')
                if not template_vars.get('video_title'):
                    template_vars['video_title'] = form_data.get('uploaded_filename', 'Uploaded Video')
            print("[SUCCESS] Template variables prepared")
        except Exception as e:
            print(f"[ERROR] Template preparation error: {e}")
            if current_analysis_id:
                fail_analysis(current_analysis_id, f"Template error: {e}")
                analysis_progress.pop(current_analysis_id, None)
            return

        # 5. TRACK PERFORMANCE for continuous improvement
        if not is_upload:
            try:
                tracker.record_prediction(form_data['tiktok_url'], metadata, gpt_result)
                print("[TRACKER] Performance data recorded")
            except Exception as e:
                print(f"[WARNING] Failed to track performance: {e}")

        # 6. CACHE RESULTS for 24-hour reuse (skip for uploads)
        if not is_upload:
            try:
                cache.save_analysis(form_data['tiktok_url'], 'full', template_vars)
                print("[CACHE] Analysis cached for future requests")
            except Exception as e:
                print(f"[WARNING] Failed to cache results: {e}")

        elapsed = _time.time() - start_time
        print(f"[SUCCESS] Analysis completed in {elapsed:.1f}s")

        # 7. STORE DATA FOR PDF GENERATION
        try:
            # Generate unique cache key for PDF
            url_or_file = form_data.get('tiktok_url') or form_data.get('uploaded_filename', 'upload')
            cache_key = hashlib.md5(
                f"{url_or_file}{_time.time()}".encode()
            ).hexdigest()[:16]

            # Get video title for PDF filename
            video_title = metadata.get('title', 'analysis') if metadata else form_data.get('uploaded_filename', 'analysis')

            # Store in pdf_cache
            pdf_cache[cache_key] = {
                'template_vars': template_vars,
                'video_title': video_title,
                'timestamp': _time.time()
            }

            # Add cache_key and analysis_id to template_vars so they can be used in template
            template_vars['pdf_cache_key'] = cache_key
            template_vars['analysis_id'] = current_analysis_id

            print(f"[PDF CACHE] Stored data with key: {cache_key}")
        except Exception as e:
            print(f"[WARNING] Failed to cache PDF data: {e}")
            cache_key = None
            # Continue anyway - PDF generation is optional

        # 8. SAVE TO USER'S HISTORY
        if user_id:
            try:
                # Refresh DB connection — analysis can take 5-10 minutes,
                # long enough for SSL/idle connections to drop
                try:
                    db.session.rollback()
                    db.engine.dispose()
                except Exception:
                    pass

                # Get thumbnail from first frame in gallery
                thumbnail_url = None
                if template_vars.get('frame_gallery'):
                    thumbnail_url = template_vars['frame_gallery'][0]

                video_url_for_db = form_data.get('tiktok_url') or f"upload://{form_data.get('uploaded_filename', 'video')}"

                if current_analysis_id:
                    # Update the existing processing analysis to completed
                    complete_analysis(
                        analysis_id=current_analysis_id,
                        video_title=video_title,
                        thumbnail_url=thumbnail_url,
                        template_vars=template_vars,
                        pdf_cache_key=cache_key
                    )
                else:
                    # Legacy: Create new analysis record
                    save_analysis_to_db(
                        user_id=user_id,
                        video_url=video_url_for_db,
                        video_title=video_title,
                        thumbnail_url=thumbnail_url,
                        template_vars=template_vars,
                        pdf_cache_key=cache_key
                    )
            except Exception as e:
                print(f"[WARNING] Failed to save to user history: {e}")
                # Continue anyway - this shouldn't block the response

        # Store hook intelligence for future cross-analysis learning
        if current_analysis_id and gpt_result.get('hook_mechanisms'):
            try:
                store_hook_intelligence(current_analysis_id, gpt_result, metadata=metadata)
            except Exception as e:
                print(f"[WARNING] Failed to store hook intelligence: {e}")

        # Store hook formulas for accumulation and categorization
        if current_analysis_id:
            try:
                store_hook_formulas(
                    current_analysis_id, gpt_result, metadata=metadata,
                    video_url=video_url_for_db, video_title=video_title,
                )
            except Exception as e:
                print(f"[WARNING] Failed to store hook formulas: {e}")

        update_progress(current_analysis_id, 'complete', 'Analysis complete!', 100)
        print("[INFO] Analysis complete, results saved to DB")

        # Clean up uploaded file
        if is_upload and uploaded_file and os.path.exists(uploaded_file):
            try:
                os.remove(uploaded_file)
                print(f"[UPLOAD] Cleaned up uploaded file: {uploaded_file}")
            except Exception as e:
                print(f"[WARNING] Failed to clean up uploaded file: {e}")

        # Clean up progress entry after a short delay
        _time.sleep(10)
        analysis_progress.pop(current_analysis_id, None)

    except ValueError as e:
        if current_analysis_id:
            fail_analysis(current_analysis_id, str(e))
            analysis_progress.pop(current_analysis_id, None)
        print(f"[USER ERROR] {str(e)}")

    except Exception as e:
        if current_analysis_id:
            fail_analysis(current_analysis_id, str(e))
            analysis_progress.pop(current_analysis_id, None)
        print(f"[ERROR] Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        ctx.pop()


@app.route("/download_pdf/<cache_key>", methods=["GET"])
@login_required
def download_pdf(cache_key):
    """
    Generate and download PDF from cached analysis results.
    Uses server-side rendering with Playwright for reliable PDF generation.
    """
    print(f"[PDF] Download request for cache_key: {cache_key}")

    # Retrieve cached data from memory, or rebuild from DB
    cached_data = pdf_cache.get(cache_key)
    if cached_data is None:
        print(f"[PDF] Cache miss for key: {cache_key}, rebuilding from DB...")
        analysis = Analysis.query.filter_by(pdf_cache_key=cache_key, user_id=current_user.id).first()
        if analysis and analysis.analysis_data:
            cached_data = {
                'template_vars': analysis.analysis_data.copy(),
                'video_title': analysis.video_title or 'analysis'
            }
            # Fill in required fields for results.html rendering
            tv = cached_data['template_vars']
            tv['video_url'] = analysis.video_url
            tv['video_title'] = analysis.video_title
            tv['thumbnail_url'] = analysis.thumbnail_url
            tv['pdf_cache_key'] = cache_key
            tv.setdefault('tiktok_url', analysis.video_url)
            tv.setdefault('platform', 'tiktok')
            tv.setdefault('scores', {})
            tv.setdefault('replication_formula', {})
            tv.setdefault('exact_hook_breakdown', {})
            tv.setdefault('all_hooks_identified', {})
            tv.setdefault('frame_gallery', [])
            if 'metadata' not in tv or not tv['metadata']:
                tv['metadata'] = {}
            tv['metadata']['url'] = analysis.video_url
            if 'transcript_quality' not in tv:
                tv['transcript_quality'] = {}
            if tv.get('transcript'):
                tv['transcript_quality']['transcript'] = tv['transcript']
                tv['transcript_quality']['has_meaningful_speech'] = True
            # Re-cache for future use
            pdf_cache[cache_key] = cached_data
            print(f"[PDF] Rebuilt from DB for analysis {analysis.id}")
        else:
            print(f"[PDF ERROR] No analysis found for cache key: {cache_key}")
            return "PDF data not found. Please re-run the analysis.", 404

    try:
        template_vars = cached_data['template_vars']
        video_title = cached_data.get('video_title', 'analysis')

        frame_count = len(template_vars.get('frame_gallery', []))
        print(f"[PDF] Rendering HTML template for: {video_title} ({frame_count} frames)")

        # Render the HTML template with all the data
        html_content = render_template("results.html", **template_vars)

        # Generate filename with timestamp
        now = datetime.now()
        date_str = now.strftime('%Y-%m-%d')
        time_str = now.strftime('%H%M')

        # Sanitize video title for filename
        safe_title = re.sub(r'[^\w\s-]', '', video_title)[:50]
        safe_title = re.sub(r'[-\s]+', '_', safe_title)
        filename = f"tiktok_{safe_title}_{date_str}_{time_str}.pdf"

        print(f"[PDF] Generating PDF: {filename}")

        # Generate PDF using playwright
        pdf_bytes = generate_pdf_sync(html_content)

        # Create response
        response = make_response(pdf_bytes)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'

        print(f"[PDF SUCCESS] Generated {len(pdf_bytes)} bytes")
        return response

    except Exception as e:
        print(f"[PDF ERROR] Failed to generate PDF: {e}")
        import traceback
        traceback.print_exc()
        return f"Failed to generate PDF: {str(e)}", 500


@app.route("/clear_cache", methods=["POST"])
@login_required
def clear_cache():
    """
    Clear all cached analyses to force fresh analysis on next request.
    Useful when fixes are deployed that affect analysis quality.
    """
    try:
        cache.clear_cache()
        return {"status": "success", "message": "Cache cleared successfully"}, 200
    except Exception as e:
        print(f"[CACHE ERROR] Failed to clear cache: {e}")
        return {"status": "error", "message": str(e)}, 500


@app.route("/preview_pattern", methods=["POST"])
@login_required
def preview_pattern():
    """
    Preview what will be stored before submitting pattern for learning.
    Shows pattern, context, constraints, and applicability.
    """
    try:
        # Admin check
        if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
            return {
                "status": "error",
                "message": "This feature is only available for admin users"
            }, 403

        data = request.json

        # Get data
        cache_key = data.get('cache_key')
        video_url = data.get('video_url')
        curator_notes = data.get('notes', '').strip()
        niche = data.get('niche', 'general')
        platform = data.get('platform', 'tiktok')
        audience = data.get('audience', '')
        video_type = data.get('video_type', '')

        print(f"[PREVIEW] cache_key received: '{cache_key}'")

        if not curator_notes:
            return {
                "status": "error",
                "message": "Please add notes about what patterns to learn from this video"
            }, 400

        # Get cached analysis
        if not cache_key:
            return {
                "status": "error",
                "message": "No cache key provided. Please re-analyze the video first."
            }, 400

        # Try to get from cache, or fall back to reconstructing from saved analysis
        if cache_key in pdf_cache:
            cached_data = pdf_cache[cache_key]
            template_vars = cached_data.get('template_vars', {})
        else:
            # Cache expired - try to get from database
            print(f"[PREVIEW] Cache expired for key {cache_key}, attempting to load from DB")

            # Find the analysis by video_url for current user
            from models import Analysis
            analysis = Analysis.query.filter_by(
                video_url=video_url,
                user_id=current_user.id
            ).order_by(Analysis.created_at.desc()).first()

            if not analysis or not analysis.analysis_data:
                return {
                    "status": "error",
                    "message": "Analysis cache expired and no saved data found. Please re-analyze the video."
                }, 404

            template_vars = analysis.analysis_data
            print(f"[PREVIEW] Loaded analysis from DB: {analysis.id}")

        # Build rich analysis context from all available data
        context_parts = []
        if template_vars.get('what_this_video_is'):
            context_parts.append(f"WHAT THIS VIDEO IS: {template_vars['what_this_video_is']}")
        if template_vars.get('why_it_performed'):
            context_parts.append(f"WHY IT PERFORMED: {template_vars['why_it_performed']}")
        if template_vars.get('viral_mechanics'):
            context_parts.append(f"VIRAL MECHANICS: {template_vars['viral_mechanics']}")
        if template_vars.get('transcript'):
            context_parts.append(f"TRANSCRIPT: {template_vars['transcript'][:500]}")
        if template_vars.get('improvements'):
            context_parts.append(f"IMPROVEMENTS: {template_vars['improvements'][:500]}")
        comment_insights = template_vars.get('comment_insights', {})
        if comment_insights and comment_insights.get('ai_insights'):
            context_parts.append(f"COMMENT INSIGHTS: {comment_insights['ai_insights'][:500]}")
        if template_vars.get('video_description'):
            context_parts.append(f"VIDEO DESCRIPTION: {template_vars['video_description'][:300]}")
        analysis_text = '\n\n'.join(context_parts) if context_parts else template_vars.get('analysis', '')

        # Get metrics
        metrics = {
            'views': data.get('views', 0),
            'engagement_rate': data.get('engagement_rate', 0),
            'watch_time': data.get('watch_time', '')
        }

        # Initialize context-aware pattern store
        from success_patterns_improved import ContextAwarePatternStore
        pattern_store = ContextAwarePatternStore()

        # Generate preview
        preview = pattern_store.preview_pattern(
            analysis_text=analysis_text,
            video_url=video_url,
            metrics=metrics,
            curator_notes=curator_notes,
            niche=niche,
            platform=platform,
            audience=audience,
            video_type=video_type
        )

        print(f"[PREVIEW] Generated pattern preview for {current_user.email}")

        return {
            "status": "success",
            "preview": preview
        }, 200

    except Exception as e:
        print(f"[ERROR] Failed to generate preview: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}, 500


@app.route("/admin/patterns")
@login_required
def admin_patterns():
    """View and manage saved knowledge patterns (admin only)."""
    if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
        return "Access denied", 403
    from models import KnowledgePattern
    patterns = KnowledgePattern.query.order_by(KnowledgePattern.created_at.desc()).all()
    return render_template("patterns.html", patterns=patterns)


## ── Content Planner Dashboard ──

@app.route("/dashboard")
@app.route("/dashboard/<int:plan_id>")
@login_required
def dashboard(plan_id=None):
    from models import VideoPlan
    plan = None
    if plan_id:
        plan = VideoPlan.query.get_or_404(plan_id)
        if plan.user_id != current_user.id:
            return "Access denied", 403
    return render_template("dashboard.html", plan=plan)


@app.route("/api/plans", methods=["GET"])
@login_required
def api_list_plans():
    from models import VideoPlan
    q = request.args.get("q", "").strip()
    query = VideoPlan.query.filter_by(user_id=current_user.id, is_archived=False)
    if q:
        query = query.filter(VideoPlan.title.ilike(f"%{q}%"))
    plans = query.order_by(VideoPlan.updated_at.desc()).all()
    return jsonify([p.to_dict() for p in plans])


@app.route("/api/plans", methods=["POST"])
@login_required
def api_create_plan():
    from models import VideoPlan, db
    data = request.json or {}
    plan = VideoPlan(
        user_id=current_user.id,
        title=data.get("title", "Untitled"),
        text_hook=data.get("text_hook"),
        visual_hook=data.get("visual_hook"),
        unexplained_curiosity=data.get("unexplained_curiosity"),
        setting=data.get("setting"),
        ongoing_satisfying_process=data.get("ongoing_satisfying_process"),
        captions=data.get("captions"),
        script=data.get("script"),
        script_tags=data.get("script_tags"),
        selected_formula=data.get("selected_formula"),
    )
    db.session.add(plan)
    db.session.commit()
    return jsonify(plan.to_dict()), 201


@app.route("/api/plans/<int:plan_id>", methods=["GET"])
@login_required
def api_get_plan(plan_id):
    from models import VideoPlan
    plan = VideoPlan.query.get_or_404(plan_id)
    if plan.user_id != current_user.id:
        return jsonify({"error": "Access denied"}), 403
    return jsonify(plan.to_dict())


@app.route("/api/plans/<int:plan_id>", methods=["PUT"])
@login_required
def api_update_plan(plan_id):
    from models import VideoPlan, db
    plan = VideoPlan.query.get_or_404(plan_id)
    if plan.user_id != current_user.id:
        return jsonify({"error": "Access denied"}), 403
    data = request.json or {}
    plan.title = data.get("title", plan.title)
    plan.text_hook = data.get("text_hook", plan.text_hook)
    plan.visual_hook = data.get("visual_hook", plan.visual_hook)
    plan.unexplained_curiosity = data.get("unexplained_curiosity", plan.unexplained_curiosity)
    plan.setting = data.get("setting", plan.setting)
    plan.ongoing_satisfying_process = data.get("ongoing_satisfying_process", plan.ongoing_satisfying_process)
    plan.captions = data.get("captions", plan.captions)
    plan.script = data.get("script", plan.script)
    plan.script_tags = data.get("script_tags", plan.script_tags)
    plan.selected_formula = data.get("selected_formula", plan.selected_formula)
    db.session.commit()
    return jsonify(plan.to_dict())


@app.route("/api/plans/<int:plan_id>", methods=["DELETE"])
@login_required
def api_delete_plan(plan_id):
    from models import VideoPlan, db
    plan = VideoPlan.query.get_or_404(plan_id)
    if plan.user_id != current_user.id:
        return jsonify({"error": "Access denied"}), 403
    db.session.delete(plan)
    db.session.commit()
    return jsonify({"status": "deleted"})


@app.route("/api/plans/<int:plan_id>/archive", methods=["POST"])
@login_required
def api_archive_plan(plan_id):
    from models import VideoPlan, db
    plan = VideoPlan.query.get_or_404(plan_id)
    if plan.user_id != current_user.id:
        return jsonify({"error": "Access denied"}), 403
    plan.is_archived = True
    db.session.commit()
    return jsonify({"status": "archived"})


FORMULA_CONCEPTS = {
    "this vs. that": "A This vs. That video is designed to compare two of anything. A concept, an object, a person, a theory. This is simply a formula that can be used in a variety of ways. Most successfully done with a Text Hook on screen that displays either “Thing vs. Thing” or “Thing vs …” relying heavily on the text hook to help the viewer understand the context while the video starts straight away into the first thing being compared.",
    "before & after": "A Before & After video showcases a transformation. The power is in the contrast — the viewer needs to clearly see the “before” state to appreciate the “after.” Works best when the transformation is dramatic and the text hook sets up what changed.",
    "don't do that, do this": "This format positions the creator as an authority by correcting a common mistake. The “don’t” creates tension and the “do this” provides the resolution. Works best when the mistake is something the viewer is probably doing right now.",
    "let me show you": "A tutorial or demonstration format where the creator walks the viewer through a process. The hook creates curiosity about the outcome, then the video delivers the “how.” Works best when the process is visual and the result is satisfying.",
    "you're doing this wrong": "This format leads with a bold claim that the viewer is making a mistake. It creates immediate curiosity and slight defensiveness, which keeps people watching to find out what they’re doing wrong.",
}


@app.route("/api/video-formulas")
@login_required
def api_video_formulas():
    """Return video formulas built from real hook formula data."""
    from models import HookFormula
    from sqlalchemy import func

    all_formulas = HookFormula.query.filter(
        HookFormula.formula_name.isnot(None),
        HookFormula.formula_name != ''
    ).order_by(HookFormula.view_count_raw.desc()).all()

    grouped = {}
    for f in all_formulas:
        name = f.formula_name.strip()
        if not name:
            continue
        key = name.lower()
        if key not in grouped:
            grouped[key] = {
                'name': name,
                'formulas': [],
                'videos': [],
                'text_hooks': [],
                'visual_hooks': [],
                'video_urls_seen': set(),
            }
        grouped[key]['formulas'].append(f)

        if f.video_url and f.video_url not in grouped[key]['video_urls_seen']:
            grouped[key]['video_urls_seen'].add(f.video_url)
            grouped[key]['videos'].append({
                'title': f.video_title or 'Untitled',
                'url': f.video_url,
            })

        if 'text' in (f.hook_types or []) and f.formula_template:
            template = f.formula_template.strip()
            if template and len(template) < 200 and template not in grouped[key]['text_hooks']:
                grouped[key]['text_hooks'].append(template)

        if 'visual' in (f.hook_types or []) and f.formula_template:
            template = f.formula_template.strip()
            if template and len(template) < 300 and template not in grouped[key]['visual_hooks']:
                grouped[key]['visual_hooks'].append(template)

    result = []
    for key, data in sorted(grouped.items(), key=lambda x: len(x[1]['formulas']), reverse=True):
        best_formula = max(data['formulas'], key=lambda f: f.view_count_raw or 0)

        concept = FORMULA_CONCEPTS.get(key, '')
        if not concept and best_formula.format_context:
            concept = best_formula.format_context

        example_lines = []
        verbal_formulas = [f for f in data['formulas'] if 'verbal' in (f.hook_types or [])]
        for vf in verbal_formulas[:2]:
            if vf.formula_template and len(vf.formula_template) > 20:
                example_lines.append(vf.formula_template)

        result.append({
            'id': key.replace(' ', '-').replace("'", '').replace(',', ''),
            'name': data['name'],
            'concept': concept,
            'bestTextHooks': data['text_hooks'][:5],
            'exampleScript': {
                'subtitle': best_formula.video_title or '',
                'lines': example_lines[:3],
            },
            'exampleVideos': data['videos'][:5],
            'count': len(data['formulas']),
            'topViews': best_formula.view_count_raw or 0,
            'bestVisualHooks': data['visual_hooks'][:3],
            'applies': {
                'text_hook': data['text_hooks'][0] if data['text_hooks'] else '',
                'visual_hook': data['visual_hooks'][0] if data['visual_hooks'] else '',
                'script_lines': example_lines[:3],
            }
        })

    if not result:
        for key, concept in FORMULA_CONCEPTS.items():
            result.append({
                'id': key.replace(' ', '-').replace("'", '').replace(',', ''),
                'name': key.title(),
                'concept': concept,
                'bestTextHooks': [],
                'exampleScript': {'subtitle': '', 'lines': []},
                'exampleVideos': [],
                'count': 0,
                'topViews': 0,
                'applies': {'text_hook': ''}
            })

    return jsonify(result)


@app.route("/admin/hooks")
@login_required
def admin_hooks():
    """View stored hook formulas (admin only)."""
    if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
        return "Access denied", 403
    from models import HookFormula
    formulas = HookFormula.query.order_by(HookFormula.created_at.desc()).all()

    type_filter = request.args.get('type', 'all')
    if type_filter != 'all':
        formulas = [f for f in formulas if f.hook_types and type_filter in f.hook_types]

    unique_videos = len(set(f.video_url for f in formulas if f.video_url))
    type_counts = {}
    for f in formulas:
        for t in (f.hook_types or []):
            type_counts[t] = type_counts.get(t, 0) + 1

    return render_template("hooks.html", formulas=formulas, unique_videos=unique_videos,
                           type_counts=type_counts, type_filter=type_filter)


@app.route("/admin/migrate-db")
@login_required
def migrate_db():
    """One-time migration from Neon to Render Postgres (admin only)."""
    if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
        return {"status": "error", "message": "Access denied"}, 403

    new_url = os.environ.get('NEW_DATABASE_URL', '').strip()
    if not new_url:
        return {"status": "error", "message": "NEW_DATABASE_URL not set"}, 400

    if new_url.startswith('postgres://'):
        new_url = new_url.replace('postgres://', 'postgresql+psycopg2://', 1)
    elif new_url.startswith('postgresql://') and '+' not in new_url.split('://')[0]:
        new_url = new_url.replace('postgresql://', 'postgresql+psycopg2://', 1)

    from sqlalchemy import create_engine, text, MetaData
    from models import User, Analysis, KnowledgePattern, HookPattern, HookFormula, ReviewFeedback

    try:
        new_engine = create_engine(new_url, pool_pre_ping=True)

        with new_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("[MIGRATE] Connected to new database")

        db.metadata.create_all(new_engine)
        print("[MIGRATE] Tables created in new database")

        results = {}

        users = User.query.all()
        with new_engine.begin() as conn:
            for u in users:
                conn.execute(text(
                    "INSERT INTO users (id, email, password_hash, created_at) "
                    "VALUES (:id, :email, :password_hash, :created_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": u.id, "email": u.email, "password_hash": u.password_hash,
                    "created_at": u.created_at})
        results['users'] = len(users)
        print(f"[MIGRATE] Users: {len(users)}")

        analyses = Analysis.query.all()
        with new_engine.begin() as conn:
            for a in analyses:
                conn.execute(text(
                    "INSERT INTO analyses (id, user_id, video_url, video_title, thumbnail_url, "
                    "status, analysis_data, pdf_cache_key, format_fingerprint, created_at, completed_at) "
                    "VALUES (:id, :user_id, :video_url, :video_title, :thumbnail_url, "
                    ":status, :analysis_data, :pdf_cache_key, :format_fingerprint, :created_at, :completed_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": a.id, "user_id": a.user_id, "video_url": a.video_url,
                    "video_title": a.video_title, "thumbnail_url": a.thumbnail_url,
                    "status": a.status,
                    "analysis_data": json.dumps(a.analysis_data) if a.analysis_data else None,
                    "pdf_cache_key": a.pdf_cache_key,
                    "format_fingerprint": json.dumps(a.format_fingerprint) if a.format_fingerprint else None,
                    "created_at": a.created_at, "completed_at": a.completed_at})
        results['analyses'] = len(analyses)
        print(f"[MIGRATE] Analyses: {len(analyses)}")

        patterns = KnowledgePattern.query.all()
        with new_engine.begin() as conn:
            for p in patterns:
                conn.execute(text(
                    "INSERT INTO knowledge_patterns (id, pattern_summary, key_insights, context, "
                    "when_to_apply, cautions, curator_notes, video_url, metrics, submitted_by, created_at) "
                    "VALUES (:id, :pattern_summary, :key_insights, :context, "
                    ":when_to_apply, :cautions, :curator_notes, :video_url, :metrics, :submitted_by, :created_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": p.id, "pattern_summary": p.pattern_summary,
                    "key_insights": json.dumps(p.key_insights) if p.key_insights else None,
                    "context": json.dumps(p.context) if p.context else None,
                    "when_to_apply": json.dumps(p.when_to_apply) if p.when_to_apply else None,
                    "cautions": json.dumps(p.cautions) if p.cautions else None,
                    "curator_notes": p.curator_notes, "video_url": p.video_url,
                    "metrics": json.dumps(p.metrics) if p.metrics else None,
                    "submitted_by": p.submitted_by, "created_at": p.created_at})
        results['knowledge_patterns'] = len(patterns)
        print(f"[MIGRATE] Knowledge patterns: {len(patterns)}")

        hook_pats = HookPattern.query.all()
        with new_engine.begin() as conn:
            for hp in hook_pats:
                conn.execute(text(
                    "INSERT INTO hook_patterns (id, analysis_id, hooks_classified, format_hook_fit, "
                    "content_format, hook_type_category, structure, content_type, "
                    "view_count_raw, performance_level, engagement_rate, comment_count, created_at) "
                    "VALUES (:id, :analysis_id, :hooks_classified, :format_hook_fit, "
                    ":content_format, :hook_type_category, :structure, :content_type, "
                    ":view_count_raw, :performance_level, :engagement_rate, :comment_count, :created_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": hp.id, "analysis_id": hp.analysis_id,
                    "hooks_classified": json.dumps(hp.hooks_classified) if hp.hooks_classified else None,
                    "format_hook_fit": hp.format_hook_fit,
                    "content_format": hp.content_format, "hook_type_category": hp.hook_type_category,
                    "structure": hp.structure, "content_type": hp.content_type,
                    "view_count_raw": hp.view_count_raw, "performance_level": hp.performance_level,
                    "engagement_rate": hp.engagement_rate, "comment_count": hp.comment_count,
                    "created_at": hp.created_at})
        results['hook_patterns'] = len(hook_pats)
        print(f"[MIGRATE] Hook patterns: {len(hook_pats)}")

        hook_forms = HookFormula.query.all()
        with new_engine.begin() as conn:
            for hf in hook_forms:
                conn.execute(text(
                    "INSERT INTO hook_formulas (id, analysis_id, formula_template, formula_name, "
                    "hook_types, format_context, category, video_url, video_title, "
                    "content_format, goal_type, view_count_raw, performance_level, created_at) "
                    "VALUES (:id, :analysis_id, :formula_template, :formula_name, "
                    ":hook_types, :format_context, :category, :video_url, :video_title, "
                    ":content_format, :goal_type, :view_count_raw, :performance_level, :created_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": hf.id, "analysis_id": hf.analysis_id,
                    "formula_template": hf.formula_template, "formula_name": hf.formula_name,
                    "hook_types": json.dumps(hf.hook_types) if hf.hook_types else None,
                    "format_context": hf.format_context, "category": hf.category,
                    "video_url": hf.video_url, "video_title": hf.video_title,
                    "content_format": hf.content_format, "goal_type": hf.goal_type,
                    "view_count_raw": hf.view_count_raw, "performance_level": hf.performance_level,
                    "created_at": hf.created_at})
        results['hook_formulas'] = len(hook_forms)
        print(f"[MIGRATE] Hook formulas: {len(hook_forms)}")

        reviews = ReviewFeedback.query.all()
        with new_engine.begin() as conn:
            for r in reviews:
                conn.execute(text(
                    "INSERT INTO review_feedback (id, analysis_id, section_name, rating, "
                    "original_text, correction, video_context, created_at) "
                    "VALUES (:id, :analysis_id, :section_name, :rating, "
                    ":original_text, :correction, :video_context, :created_at) "
                    "ON CONFLICT (id) DO NOTHING"
                ), {"id": r.id, "analysis_id": r.analysis_id,
                    "section_name": r.section_name, "rating": r.rating,
                    "original_text": r.original_text, "correction": r.correction,
                    "video_context": json.dumps(r.video_context) if r.video_context else None,
                    "created_at": r.created_at})
        results['review_feedback'] = len(reviews)
        print(f"[MIGRATE] Review feedback: {len(reviews)}")

        tables_with_ids = ['users', 'analyses', 'knowledge_patterns',
                           'hook_patterns', 'hook_formulas', 'review_feedback']
        with new_engine.begin() as conn:
            for table in tables_with_ids:
                conn.execute(text(
                    f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)"
                ))
        print("[MIGRATE] Sequences reset")

        new_engine.dispose()

        results['status'] = 'success'
        results['message'] = 'Migration complete. Now swap DATABASE_URL to the Render Postgres Internal URL and remove NEW_DATABASE_URL.'
        print(f"[MIGRATE] Complete: {results}")
        return results

    except Exception as e:
        print(f"[MIGRATE ERROR] {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}, 500


@app.route("/admin/patterns/<int:pattern_id>", methods=["DELETE"])
@login_required
def delete_pattern(pattern_id):
    """Delete a saved knowledge pattern (admin only)."""
    if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
        return {"status": "error", "message": "Access denied"}, 403
    from models import KnowledgePattern
    pattern = KnowledgePattern.query.get(pattern_id)
    if not pattern:
        return {"status": "error", "message": "Pattern not found"}, 404
    db.session.delete(pattern)
    db.session.commit()
    print(f"[LEARNING] Pattern #{pattern_id} deleted by {current_user.email}")
    return {"status": "success", "message": f"Pattern #{pattern_id} deleted"}, 200


@app.route("/submit_for_learning", methods=["POST"])
@login_required
def submit_for_learning():
    """
    Submit a video for learning (Admin only: christina@superlunardesign.com).
    Stores format patterns with context, constraints, and applicability rules.
    """
    try:
        # Admin check - must be logged in as admin
        if not current_user.is_authenticated or current_user.email.lower() != 'christina@superlunardesign.com':
            return {
                "status": "error",
                "message": "This feature is only available for admin users"
            }, 403

        data = request.json

        # Get data
        cache_key = data.get('cache_key')
        video_url = data.get('video_url')
        curator_notes = data.get('notes', '').strip()
        pattern_data = data.get('pattern_data')  # From preview

        if not curator_notes:
            return {
                "status": "error",
                "message": "Please add notes about what patterns to learn from this video"
            }, 400

        # Get metrics
        metrics = {
            'views': data.get('views', 0),
            'engagement_rate': data.get('engagement_rate', 0),
            'watch_time': data.get('watch_time', ''),
            'curator_notes': curator_notes,
            'submitted_by': current_user.email,
            'submission_date': datetime.now().isoformat()
        }

        # If no pattern_data from preview, generate one now (requires cache)
        if not pattern_data:
            if cache_key not in pdf_cache:
                return {"status": "error", "message": "Analysis expired. Please preview the pattern first, then submit."}, 404

            cached_data = pdf_cache[cache_key]
            template_vars = cached_data.get('template_vars', {})
            analysis_text = template_vars.get('analysis', '')

            from success_patterns_improved import ContextAwarePatternStore
            pattern_store = ContextAwarePatternStore()
            preview = pattern_store.preview_pattern(
                analysis_text=analysis_text,
                video_url=video_url,
                metrics=metrics,
                curator_notes=curator_notes,
                niche=data.get('niche', 'general'),
                platform=data.get('platform', 'tiktok'),
                audience=data.get('audience', ''),
                video_type=data.get('video_type', '')
            )
            pattern_data = preview['preview']

        # Save to database as KnowledgePattern
        from models import KnowledgePattern
        knowledge_pattern = KnowledgePattern(
            pattern_summary=pattern_data.get('pattern_summary', ''),
            key_insights=pattern_data.get('key_insights', []),
            context=pattern_data.get('context', {}),
            when_to_apply=pattern_data.get('when_to_apply', []),
            cautions=pattern_data.get('cautions', []),
            curator_notes=curator_notes,
            video_url=video_url,
            metrics=metrics,
            submitted_by=current_user.email,
        )
        db.session.add(knowledge_pattern)
        db.session.commit()

        print(f"[LEARNING] Pattern saved to DB (id={knowledge_pattern.id}) by {current_user.email}")
        print(f"  Pattern: {pattern_data.get('pattern_summary', 'N/A')}")

        return {
            "status": "success",
            "message": f"Knowledge pattern saved! (ID: {knowledge_pattern.id}) It will be used in future analyses."
        }, 200

    except Exception as e:
        print(f"[ERROR] Failed to submit for learning: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}, 500


# ==============================
# REVIEW / FEEDBACK MODE (Fine-tuning data collection)
# ==============================

@app.route("/review/submit", methods=["POST"])
@login_required
def submit_review():
    """Submit per-section review feedback on an analysis (admin only)."""
    if current_user.email.lower() != 'christina@superlunardesign.com':
        return {"status": "error", "message": "Access denied"}, 403

    data = request.json
    analysis_id = data.get('analysis_id')
    sections = data.get('sections', [])

    if not analysis_id or not sections:
        return {"status": "error", "message": "Missing analysis_id or sections"}, 400

    analysis = Analysis.query.get(analysis_id)
    if not analysis:
        return {"status": "error", "message": "Analysis not found"}, 404

    analysis_data = analysis.analysis_data or {}
    video_context = {
        'video_url': analysis.video_url,
        'content_type': analysis_data.get('content_type', ''),
        'transcript_snippet': (analysis_data.get('transcript') or '')[:500],
        'view_count': analysis_data.get('view_count', ''),
        'niche': analysis_data.get('niche', ''),
    }

    saved = 0
    for section in sections:
        rating = section.get('rating')
        if not rating or rating not in ('accurate', 'partial', 'wrong'):
            continue

        fb = ReviewFeedback(
            analysis_id=analysis_id,
            section_name=section['section_name'],
            rating=rating,
            original_text=section.get('original_text', ''),
            correction=section.get('correction') if rating != 'accurate' else None,
            video_context=video_context,
        )
        db.session.add(fb)
        saved += 1

    db.session.commit()
    print(f"[REVIEW] Saved {saved} section reviews for analysis #{analysis_id}")
    return {"status": "success", "message": f"Saved {saved} section reviews", "saved": saved}, 200


@app.route("/review/export")
@login_required
def export_reviews():
    """Export all review feedback as JSONL for fine-tuning (admin only)."""
    if current_user.email.lower() != 'christina@superlunardesign.com':
        return "Access denied", 403

    reviews = ReviewFeedback.query.order_by(ReviewFeedback.created_at.asc()).all()

    lines = []
    for r in reviews:
        pair = r.to_training_pair()
        lines.append(json.dumps(pair))

    response = make_response('\n'.join(lines))
    response.headers['Content-Type'] = 'application/jsonl'
    response.headers['Content-Disposition'] = 'attachment; filename=review_training_data.jsonl'
    print(f"[REVIEW] Exported {len(lines)} training pairs")
    return response


@app.route("/review/stats")
@login_required
def review_stats():
    """Quick stats on accumulated review data (admin only)."""
    if current_user.email.lower() != 'christina@superlunardesign.com':
        return {"status": "error", "message": "Access denied"}, 403

    total = ReviewFeedback.query.count()
    accurate = ReviewFeedback.query.filter_by(rating='accurate').count()
    partial = ReviewFeedback.query.filter_by(rating='partial').count()
    wrong = ReviewFeedback.query.filter_by(rating='wrong').count()
    analyses_reviewed = db.session.query(db.func.count(db.func.distinct(ReviewFeedback.analysis_id))).scalar()

    return {
        "total_reviews": total,
        "accurate": accurate,
        "partial": partial,
        "wrong": wrong,
        "analyses_reviewed": analyses_reviewed,
        "training_pairs_with_corrections": partial + wrong,
    }, 200


# ==============================
# USER HISTORY AND ANALYSIS MANAGEMENT
# ==============================

@app.route("/history")
@login_required
def history():
    """Display user's analysis history."""
    page = request.args.get('page', 1, type=int)
    per_page = 12

    # Check for any in-progress analysis
    processing = Analysis.query.filter_by(
        user_id=current_user.id,
        status='processing'
    ).first()

    # Show completed analyses (and legacy ones without status)
    pagination = Analysis.query.filter_by(user_id=current_user.id)\
        .filter(Analysis.status.in_(['completed', None]))\
        .order_by(Analysis.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)

    return render_template(
        'history.html',
        analyses=pagination.items,
        pagination=pagination,
        processing=processing
    )


@app.route("/analysis/<int:analysis_id>")
@login_required
def view_analysis(analysis_id):
    """View a specific past analysis."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()

    if not analysis:
        flash('Analysis not found.', 'error')
        return redirect(url_for('history'))

    template_vars = None

    # First, try to get full data from PDF cache (has complete template_vars)
    if analysis.pdf_cache_key and analysis.pdf_cache_key in pdf_cache:
        cached_data = pdf_cache[analysis.pdf_cache_key]
        template_vars = cached_data.get('template_vars', {}).copy()
        print(f"[VIEW] Using full cached data for analysis {analysis_id}")

    # Fall back to lightweight database data
    if not template_vars:
        template_vars = analysis.analysis_data or {}
        print(f"[VIEW] Using lightweight DB data for analysis {analysis_id}")
        print(f"[VIEW] DB data keys: {list(template_vars.keys()) if template_vars else 'None'}")
        print(f"[VIEW] Has replication_formula: {'replication_formula' in template_vars}")
        print(f"[VIEW] Has scores: {'scores' in template_vars}")
        print(f"[VIEW] Has transcript: {'transcript' in template_vars}")
        print(f"[VIEW] Has video_description: {'video_description' in template_vars}")
        if 'transcript' in template_vars:
            print(f"[VIEW] Transcript length: {len(template_vars['transcript']) if template_vars['transcript'] else 0}")
        if 'video_description' in template_vars:
            print(f"[VIEW] Description: {template_vars['video_description'][:100] if template_vars['video_description'] else 'None'}")

    # Add context from database record
    template_vars['video_url'] = analysis.video_url
    template_vars['video_title'] = analysis.video_title
    template_vars['thumbnail_url'] = analysis.thumbnail_url
    template_vars['created_at'] = analysis.created_at
    template_vars['analysis_id'] = analysis.id
    template_vars['pdf_cache_key'] = analysis.pdf_cache_key
    template_vars['is_saved_analysis'] = True  # Flag for template to know this is saved

    # Ensure all required fields have safe defaults for results.html
    template_vars.setdefault('tiktok_url', analysis.video_url)
    template_vars.setdefault('platform', 'tiktok')
    template_vars.setdefault('target_duration', '30')
    template_vars.setdefault('goal', 'engagement')
    template_vars.setdefault('niche', 'general')
    template_vars.setdefault('scores', {})
    template_vars.setdefault('replication_formula', {})
    template_vars.setdefault('exact_hook_breakdown', {})
    template_vars.setdefault('all_hooks_identified', {})
    template_vars.setdefault('simple_view', {})
    template_vars.setdefault('frame_gallery', [])
    template_vars.setdefault('frame_analyses', [])
    if not template_vars.get('transcript_plain') and template_vars.get('transcript'):
        template_vars['transcript_plain'] = _strip_transcript_timestamps(template_vars['transcript'])

    # CRITICAL: Set fields needed by results.html template
    # results.html expects 'video_thumbnail' and 'metadata.url'
    template_vars.setdefault('video_thumbnail', analysis.thumbnail_url)

    # Set metadata with URL for "View Original Video" link
    if 'metadata' not in template_vars or not template_vars['metadata']:
        template_vars['metadata'] = {}
    template_vars['metadata']['url'] = analysis.video_url
    if template_vars.get('music_info'):
        template_vars['metadata']['track'] = template_vars['music_info']

    # Set transcript_quality with transcript text if available
    if 'transcript_quality' not in template_vars or not template_vars['transcript_quality']:
        template_vars['transcript_quality'] = {}

    # Ensure transcript field is accessible for templates (both direct and nested)
    if 'transcript' in template_vars and template_vars['transcript']:
        # Keep transcript at top level for analysis_summary.html
        # Also set in transcript_quality for results.html compatibility
        template_vars['transcript_quality']['transcript'] = template_vars['transcript']
        template_vars['transcript_quality']['has_meaningful_speech'] = True
    else:
        # No transcript saved, mark as non-speech and set empty string
        template_vars['transcript_quality']['has_meaningful_speech'] = False
        template_vars['transcript'] = ''  # Ensure field exists even if empty

    # Try to use full results template, fall back to summary if it fails
    try:
        return render_template("results.html", **template_vars)
    except Exception as e:
        print(f"[WARNING] Could not render results.html for saved analysis: {e}")
        import traceback
        traceback.print_exc()
        return render_template("analysis_summary.html", **template_vars)


@app.route("/analysis/<int:analysis_id>", methods=["DELETE"])
@login_required
def delete_analysis(analysis_id):
    """Delete a specific analysis."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()

    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404

    try:
        from models import HookFormula
        HookFormula.query.filter_by(analysis_id=analysis_id).delete()
        db.session.delete(analysis)
        db.session.commit()
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        db.session.rollback()
        print(f"[ERROR] Failed to delete analysis: {e}")
        return jsonify({'error': str(e)}), 500


@app.route("/debug/cleanup-duplicate-formulas")
@login_required
def cleanup_duplicate_formulas():
    """One-time cleanup of duplicate hook formulas from reanalyzed videos."""
    if current_user.email.lower() != 'christina@superlunardesign.com':
        return "Admin only", 403

    from models import HookFormula
    from sqlalchemy import func

    dupes = db.session.query(HookFormula.video_url, func.count(HookFormula.id).label('cnt')) \
        .filter(HookFormula.video_url != '') \
        .group_by(HookFormula.video_url) \
        .having(func.count(HookFormula.id) > 1) \
        .all()

    removed_old = 0
    removed_overlap = 0
    kept = 0
    for video_url, count in dupes:
        formulas = HookFormula.query.filter_by(video_url=video_url) \
            .order_by(HookFormula.analysis_id.desc()).all()
        newest_analysis_id = formulas[0].analysis_id
        # Remove formulas from older analyses
        for f in formulas:
            if f.analysis_id != newest_analysis_id:
                db.session.delete(f)
                removed_old += 1

        # Remove near-duplicate templates within the same analysis
        newest = [f for f in formulas if f.analysis_id == newest_analysis_id]
        seen_templates = []
        for f in newest:
            clean = f.formula_template.split('(')[0].strip().lower()
            is_dup = any(clean in s or s in clean for s in seen_templates)
            if is_dup:
                db.session.delete(f)
                removed_overlap += 1
            else:
                seen_templates.append(clean)
                kept += 1

    db.session.commit()
    return f"Cleanup complete: removed {removed_old} old-analysis dupes + {removed_overlap} same-analysis overlaps, kept {kept} across {len(dupes)} videos."


@app.route("/debug/db-check")
@login_required
def debug_db_check():
    """Debug route to check what's actually saved in database."""
    # Admin only
    if current_user.email.lower() != 'christina@superlunardesign.com':
        return "Admin only", 403

    # Get latest analysis for this user
    latest = Analysis.query.filter_by(user_id=current_user.id).order_by(Analysis.id.desc()).first()

    if not latest:
        return render_template('debug_db.html',
                             analysis={'id': 'N/A', 'video_title': 'No analyses found', 'status': 'N/A', 'created_at': 'N/A'},
                             data_keys='None',
                             transcript_status={'exists': False},
                             description_status={'exists': False},
                             data_items=[])

    # Prepare transcript status
    transcript_status = {'exists': False, 'has_content': False}
    if latest.analysis_data and 'transcript' in latest.analysis_data:
        transcript = latest.analysis_data['transcript']
        transcript_status['exists'] = True
        if transcript:
            transcript_status['has_content'] = True
            transcript_status['length'] = len(transcript)
            transcript_status['preview'] = transcript[:500] + '...' if len(transcript) > 500 else transcript

    # Prepare description status
    description_status = {'exists': False, 'has_content': False}
    if latest.analysis_data and 'video_description' in latest.analysis_data:
        desc = latest.analysis_data['video_description']
        description_status['exists'] = True
        if desc:
            description_status['has_content'] = True
            description_status['content'] = desc

    # Prepare data items list
    data_items = []
    if latest.analysis_data:
        for key in latest.analysis_data.keys():
            value = latest.analysis_data[key]
            value_type = type(value).__name__
            value_preview = str(value)[:100] if value else 'None/Empty'
            data_items.append({
                'key': key,
                'type': value_type,
                'preview': value_preview
            })

    return render_template('debug_db.html',
                         analysis=latest,
                         data_keys=str(list(latest.analysis_data.keys()) if latest.analysis_data else 'None'),
                         transcript_status=transcript_status,
                         description_status=description_status,
                         data_items=data_items)


@app.route("/analysis/<int:analysis_id>/status")
@login_required
def analysis_status(analysis_id):
    """Check the status of an analysis."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()

    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404

    result = {
        'status': analysis.status or 'completed',
        'video_title': analysis.video_title,
        'created_at': analysis.created_at.strftime('%B %d, %Y at %I:%M %p') if analysis.created_at else None
    }

    if analysis.status == 'processing' and analysis_id in analysis_progress:
        progress = analysis_progress[analysis_id]
        result['stage'] = progress['stage']
        result['detail'] = progress['detail']
        result['percent'] = progress['percent']
        if progress.get('preview'):
            result['preview'] = progress['preview']

    return jsonify(result)


@app.route("/analysis/<int:analysis_id>/cancel", methods=["POST"])
@login_required
def cancel_analysis(analysis_id):
    """Cancel a stuck processing analysis so the user can start a new one."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id, status='processing').first()
    if analysis:
        fail_analysis(analysis_id, "Cancelled by user")
        analysis_progress.pop(analysis_id, None)
        return jsonify({'success': True})
    return jsonify({'error': 'Analysis not found or not processing'}), 404


@app.route("/check_existing", methods=["POST"])
@login_required
def check_existing():
    """Check if user has already analyzed this video URL."""
    data = request.get_json()
    video_url = data.get('url', '').strip()

    if not video_url:
        return jsonify({'exists': False})

    # Normalize URL for comparison (remove query params, etc.)
    normalized_url = normalize_video_url(video_url)

    # Check for existing analysis
    existing = Analysis.query.filter_by(
        user_id=current_user.id,
        video_url=normalized_url
    ).order_by(Analysis.created_at.desc()).first()

    if existing:
        return jsonify({
            'exists': True,
            'analysis_id': existing.id,
            'video_title': existing.video_title,
            'created_at': existing.created_at.strftime('%B %d, %Y')
        })

    return jsonify({'exists': False})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """API endpoint for MCP server to trigger analyses.
    Authenticates via MCP_AUTH_TOKEN, not session cookies.
    """
    data = request.get_json()
    auth_token = data.get("auth_token", "")
    expected_token = os.environ.get("MCP_AUTH_TOKEN", "")

    if not expected_token or auth_token != expected_token:
        return jsonify({"status": "error", "message": "Invalid auth token"}), 403

    video_url = data.get("video_url", "").strip()
    if not video_url:
        return jsonify({"status": "error", "message": "video_url is required"}), 400

    # Find admin user to associate the analysis with
    admin_user = User.query.filter_by(email='christina@superlunardesign.com').first()
    if not admin_user:
        return jsonify({"status": "error", "message": "Admin user not found"}), 500

    # Create processing record
    processing_record = create_processing_analysis(admin_user.id, video_url)
    if not processing_record:
        return jsonify({"status": "error", "message": "Failed to create analysis record"}), 500

    analysis_id = processing_record.id

    form_data = {
        'tiktok_url': video_url,
        'view_count': data.get("view_count", ""),
        'creator_note': data.get("creator_note", ""),
        'strategy': 'smart',
        'frames_per_minute': '24',
        'cap': '40',
        'scene_threshold': '0.24',
        'platform': 'tiktok',
        'target_duration': '30',
        'goal': data.get('goal', '') or 'viral_reach',
        'tone': 'confident, friendly',
        'audience': 'creators and small business owners',
        'analysis_depth': 'standard',
        'force_refresh': True,
        'results_speed': data.get("speed_tier", "standard"),
    }

    update_progress(analysis_id, 'starting', 'Initializing analysis...', 0)

    thread = threading.Thread(
        target=_run_analysis_background,
        args=(form_data, admin_user.id, analysis_id),
        daemon=True
    )
    thread.start()

    return jsonify({
        "status": "success",
        "analysis_id": analysis_id,
        "message": f"Analysis started. Poll /api/analyze/{analysis_id}/status for progress."
    }), 200


@app.route("/api/analysis/<int:analysis_id>/pdf", methods=["GET"])
def api_analysis_pdf(analysis_id):
    """API endpoint for MCP server to get a PDF download URL.
    Authenticates via MCP_AUTH_TOKEN, not session cookies.
    """
    auth_token = request.args.get("auth_token", "")
    expected_token = os.environ.get("MCP_AUTH_TOKEN", "")

    if not expected_token or auth_token != expected_token:
        return jsonify({"status": "error", "message": "Invalid auth token"}), 403

    analysis = Analysis.query.get(analysis_id)
    if not analysis:
        return jsonify({"status": "error", "message": "Analysis not found"}), 404
    if analysis.status != "completed":
        return jsonify({"status": "error", "message": f"Analysis status is '{analysis.status}'"}), 400

    cache_key = analysis.pdf_cache_key
    if not cache_key:
        return jsonify({"status": "error", "message": "No PDF available for this analysis"}), 404

    app_url = os.environ.get("APP_URL", request.host_url.rstrip("/"))
    pdf_url = f"{app_url}/download_pdf/{cache_key}"

    return jsonify({
        "status": "success",
        "analysis_id": analysis_id,
        "video_title": analysis.video_title,
        "pdf_url": pdf_url,
        "pdf_cache_key": cache_key,
    }), 200


def normalize_video_url(url):
    """Normalize TikTok URL for comparison."""
    # Extract video ID from various TikTok URL formats
    import re

    # Remove query parameters
    url = url.split('?')[0]

    # Handle various TikTok URL formats
    patterns = [
        r'tiktok\.com/@[\w.]+/video/(\d+)',
        r'tiktok\.com/t/(\w+)',
        r'vm\.tiktok\.com/(\w+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return url  # Return cleaned URL

    return url


def get_user_processing_analysis(user_id):
    """Check if user has an analysis currently in progress."""
    try:
        # Find any analysis with status='processing' for this user
        processing = Analysis.query.filter_by(
            user_id=user_id,
            status='processing'
        ).first()
        return processing
    except Exception as e:
        print(f"[DB ERROR] Failed to check processing analysis: {e}")
        return None


def create_processing_analysis(user_id, video_url):
    """Create a new analysis record with status='processing'.

    Old completed analyses are NOT marked as 'replaced' here — that happens
    in complete_analysis() once the new one finishes successfully. This way
    the old analysis stays visible in history while the new one is processing.
    """
    try:
        normalized_url = normalize_video_url(video_url)

        analysis = Analysis(
            user_id=user_id,
            video_url=normalized_url,
            status='processing'
        )

        db.session.add(analysis)
        db.session.commit()

        print(f"[DB] Created processing analysis {analysis.id} for user {user_id}")
        return analysis
    except Exception as e:
        db.session.rollback()
        print(f"[DB ERROR] Failed to create processing analysis: {e}")
        return None


def complete_analysis(analysis_id, video_title, thumbnail_url, template_vars, pdf_cache_key):
    """Update a processing analysis to completed with results."""
    try:
        analysis = Analysis.query.get(analysis_id)
        if not analysis:
            print(f"[DB ERROR] Analysis {analysis_id} not found")
            return False

        # Create lightweight analysis data (exclude large base64 images)
        # Include all fields needed by results.html and analysis_summary.html templates
        lightweight_data = {
            # Basic info
            'video_title': template_vars.get('video_title'),
            'creator': template_vars.get('creator'),
            'platform': template_vars.get('platform', 'tiktok'),
            'target_duration': template_vars.get('target_duration'),
            'goal': template_vars.get('goal'),
            'niche': template_vars.get('niche', 'general'),

            # Metrics
            'view_count': template_vars.get('view_count'),
            'like_count': template_vars.get('like_count'),
            'comment_count': template_vars.get('comment_count'),
            'share_count': template_vars.get('share_count'),

            # Content (IMPORTANT: Include transcript for history view)
            'video_description': template_vars.get('video_description'),
            'hashtags': template_vars.get('hashtags'),
            'audio_type': template_vars.get('audio_type'),
            'music_info': template_vars.get('music_info'),
            'music_artist': template_vars.get('music_artist'),
            'transcript': template_vars.get('transcript', ''),  # CRITICAL: Save transcript text
            'transcript_plain': template_vars.get('transcript_plain', ''),

            # Hook and Loop analysis (for analysis_summary.html)
            'hook': template_vars.get('hook', ''),
            'loop': template_vars.get('loop', ''),

            # Comment Analysis (for displaying viewer insights)
            'comment_insights': template_vars.get('comment_insights'),

            # Analysis results
            'what_this_video_is': template_vars.get('what_this_video_is'),
            'why_it_performed': template_vars.get('why_it_performed'),
            'replication_formula': template_vars.get('replication_formula', {}),
            'improvements': template_vars.get('improvements'),
            'viral_mechanics': template_vars.get('viral_mechanics'),
            'follow_up_ideas': template_vars.get('follow_up_ideas', ''),
            'performance_prediction': template_vars.get('performance_prediction'),
            'scores': template_vars.get('scores', {}),
            'exact_hook_breakdown': template_vars.get('exact_hook_breakdown', {}),
            'all_hooks_identified': template_vars.get('all_hooks_identified', {}),

            # Frame gallery (base64 images — persist across deploys)
            'frame_gallery': template_vars.get('frame_gallery', []),
            'frame_analyses': template_vars.get('frame_analyses', []),

            # Format fingerprint for cross-video comparison
            'format_fingerprint': template_vars.get('format_fingerprint', {}),
            'format_match': template_vars.get('format_match'),

            # Hook intelligence
            'hook_mechanisms': template_vars.get('hook_mechanisms', {}),
            'hook_intelligence': template_vars.get('hook_intelligence', []),

            # Performance classification and content goal
            'performance_classification': template_vars.get('performance_classification', {}),
            'content_goal': template_vars.get('content_goal', {}),
            'performance_section_type': template_vars.get('performance_section_type', 'performed'),
            'replication_section_type': template_vars.get('replication_section_type', 'replication'),

            # Simple view
            'simple_view': template_vars.get('simple_view', {}),

            # Upload flag
            'is_upload': template_vars.get('is_upload', False),

            # Legacy fields
            'goal_analysis': template_vars.get('goal_analysis'),
            'overall_assessment': template_vars.get('overall_assessment'),
            'primary_strengths': template_vars.get('primary_strengths'),
            'areas_for_improvement': template_vars.get('areas_for_improvement'),
        }

        analysis.video_title = video_title
        analysis.thumbnail_url = thumbnail_url
        analysis.analysis_data = lightweight_data
        analysis.format_fingerprint = template_vars.get('format_fingerprint', {})
        analysis.pdf_cache_key = pdf_cache_key
        analysis.status = 'completed'
        analysis.completed_at = datetime.utcnow()

        # Now that the new analysis succeeded, mark older completed analyses
        # of the same video as 'replaced' so history doesn't show duplicates
        if analysis.video_url:
            older = Analysis.query.filter(
                Analysis.user_id == analysis.user_id,
                Analysis.video_url == analysis.video_url,
                Analysis.status == 'completed',
                Analysis.id != analysis_id,
            ).all()
            if older:
                print(f"[DB] Marking {len(older)} prior analysis(es) as replaced")
                for old in older:
                    old.status = 'replaced'

        # Debug: Check what's being saved
        print(f"[DB] Saving analysis {analysis_id}")
        print(f"[DB] lightweight_data keys: {list(lightweight_data.keys())}")
        print(f"[DB] Has replication_formula: {'replication_formula' in lightweight_data}")
        print(f"[DB] Has scores: {'scores' in lightweight_data}")
        print(f"[DB] Replication formula type: {type(lightweight_data.get('replication_formula'))}")
        sv = lightweight_data.get('simple_view', {})
        print(f"[DB] Simple view: {len(sv)} keys, short_answer={bool(sv.get('short_answer'))}")

        db.session.commit()

        print(f"[DB] Completed analysis {analysis_id}: {video_title}")
        return True
    except Exception as e:
        db.session.rollback()
        print(f"[DB ERROR] Failed to complete analysis: {e}")

        # Retry once on connection errors (SSL dropped during long analysis)
        if 'SSL' in str(e) or 'connection' in str(e).lower() or 'closed' in str(e).lower():
            print(f"[DB] Connection error detected, retrying with fresh connection...")
            try:
                db.engine.dispose()
                analysis = Analysis.query.get(analysis_id)
                if analysis:
                    analysis.video_title = video_title
                    analysis.thumbnail_url = thumbnail_url
                    analysis.analysis_data = lightweight_data
                    analysis.format_fingerprint = template_vars.get('format_fingerprint', {})
                    analysis.pdf_cache_key = pdf_cache_key
                    analysis.status = 'completed'
                    analysis.completed_at = datetime.utcnow()
                    db.session.commit()
                    print(f"[DB] Retry succeeded for analysis {analysis_id}")
                    return True
            except Exception as retry_err:
                db.session.rollback()
                print(f"[DB ERROR] Retry also failed: {retry_err}")

        return False


def fail_analysis(analysis_id, error_message=None):
    """Mark an analysis as failed."""
    try:
        analysis = Analysis.query.get(analysis_id)
        if analysis:
            analysis.status = 'failed'
            analysis.analysis_data = {'error': error_message} if error_message else None
            db.session.commit()
            print(f"[DB] Marked analysis {analysis_id} as failed")
    except Exception as e:
        db.session.rollback()
        print(f"[DB ERROR] Failed to mark analysis as failed: {e}")


def save_analysis_to_db(user_id, video_url, video_title, thumbnail_url, template_vars, pdf_cache_key):
    """Save analysis results to database for the user (legacy function for backward compatibility)."""
    try:
        # Normalize URL
        normalized_url = normalize_video_url(video_url)

        # Create lightweight analysis data (exclude large base64 images)
        # The full data is preserved in pdf_cache for PDF downloads
        lightweight_data = {
            'video_title': template_vars.get('video_title'),
            'creator': template_vars.get('creator'),
            'goal_analysis': template_vars.get('goal_analysis'),
            'view_count': template_vars.get('view_count'),
            'like_count': template_vars.get('like_count'),
            'comment_count': template_vars.get('comment_count'),
            'share_count': template_vars.get('share_count'),
            'video_description': template_vars.get('video_description'),
            'hashtags': template_vars.get('hashtags'),
            'overall_assessment': template_vars.get('overall_assessment'),
            'primary_strengths': template_vars.get('primary_strengths'),
            'areas_for_improvement': template_vars.get('areas_for_improvement'),
            'audio_type': template_vars.get('audio_type'),
            'music_info': template_vars.get('music_info'),
            'music_artist': template_vars.get('music_artist'),
            'frame_gallery': template_vars.get('frame_gallery', []),
            'frame_analyses': template_vars.get('frame_analyses', []),
            'format_fingerprint': template_vars.get('format_fingerprint', {}),
            'format_match': template_vars.get('format_match'),
            'comment_insights': template_vars.get('comment_insights'),
            'hook_mechanisms': template_vars.get('hook_mechanisms', {}),
            'hook_intelligence': template_vars.get('hook_intelligence', []),
            'performance_classification': template_vars.get('performance_classification', {}),
            'content_goal': template_vars.get('content_goal', {}),
            'performance_section_type': template_vars.get('performance_section_type', 'performed'),
            'replication_section_type': template_vars.get('replication_section_type', 'replication'),
            'simple_view': template_vars.get('simple_view', {}),
        }

        # Create analysis record
        analysis = Analysis(
            user_id=user_id,
            video_url=normalized_url,
            video_title=video_title,
            thumbnail_url=thumbnail_url,
            format_fingerprint=template_vars.get('format_fingerprint', {}),
            analysis_data=lightweight_data,
            pdf_cache_key=pdf_cache_key,
            status='completed',
            completed_at=datetime.utcnow()
        )

        db.session.add(analysis)
        db.session.commit()

        print(f"[DB] Saved analysis for user {user_id}: {video_title}")
        return analysis.id
    except Exception as e:
        db.session.rollback()
        print(f"[DB ERROR] Failed to save analysis: {e}")
        return None


if __name__ == "__main__":
    validate_dependencies()
    app.run(host="0.0.0.0", port=10000, debug=True)
