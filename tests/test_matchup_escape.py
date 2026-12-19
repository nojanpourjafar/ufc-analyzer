import json
import subprocess
from html.parser import HTMLParser

from ufc_analyzer.site import MATCHUP_JS


def test_datalist_preserves_names_with_html_special_characters():
    names = ["A &quot; B", 'C < D > "E" & F', "G O'Neil"]
    model = json.dumps({"fighters": dict.fromkeys(names)})
    setup = f"""
        const list = {{}};
        const elements = {{
            "model-data": {{textContent: {json.dumps(model)}}},
            "fighter-list": list
        }};
        globalThis.document = {{
            getElementById: id => elements[id] ?? {{value: "", addEventListener() {{}}}}
        }};
        globalThis.location = {{hash: ""}};
    """
    script = MATCHUP_JS.removeprefix("<script>").removesuffix("</script>")
    result = subprocess.run(
        ["node", "-e", setup + script + "console.log(list.innerHTML);"],
        check=True,
        capture_output=True,
        text=True,
    )
    options = []

    class DatalistParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "option":
                options.append(attrs)

    DatalistParser().feed(result.stdout)
    assert options == [[("value", name)] for name in names]
