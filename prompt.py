def generate_gemini_completion(prompt):
    # Set up the request content
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt),
            ],
        ),
    ]

    # Configure response format
    generate_content_config = types.GenerateContentConfig(
        response_mime_type="text/plain",
    )

    # Generate content and collect response
    full_response = ""
    try:
        # For simplicity, we'll use the non-streaming version
        response = genai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=generate_content_config,
        )
        full_response = response.text
    except Exception as e:
        print(f"Error generating content: {str(e)}")
        full_response = f"ERROR: {str(e)}"

    return full_response

# Set your API key - either in environment variable or directly
# os.environ["GEMINI_API_KEY"] = "your-api-key-here"  # Uncomment and set if not using env var
# Or initialize client with direct key
genai_client = genai.Client(
    api_key="",
)



# Read your parquet file
result = pd.read_parquet("projet/rag/speech_annotation_500.parquet")

def define_prompt(summary):
    complete_prompt = f"""You have been submitted this speech at the French parliamentary assembly:

{summary}

As you can notice all the speech has a specific speech id (the "id_syceron") that make it possible to identify it in the database of the French assembly. Also each French representative is associated to their own groups with their own political identity. Occasionally external persons or representative from the government can talk as well.

I would like to annotate the speech at the sentence level.

You should start your annotation by segmenting the speech into meaningful sentence units with a unique id composed like this: id_syceron + "_" + sentence_id.

<sentence id="4909085_1">
Messieurs et mesdames les députés
</sentence>

<sentence id="4909085_2">
Je déclare la session ouverte
</sentence>

Then for each sentence can use the following field, only if they are applicable.

<epistemic_claim>
*historical reference: Should refer to a historical event on any scale, both national/international level or relating to institutional events, such as previous votes
*practical necessity: Should refer to argumentation based on practical needs (i.e. of a specific population, on an economic or legal basis, or institutional constraints)
*values: Should refer to normative frameworks appealing to either general moral ideals (freedom, equality) or specific political ideologies. It is not enough to simple mention an ideology by name (e.g. "extrême gauche"), the argumentation should be justified on ideological/value-based grounds.
*expert knowledge: Should refer to instances where the speaker bases their argumentation on other experts, i.e. scientists, associations in the field
*common sense: Should refer to instances where the speaker frames their argumentation as a given fact that no one could contest, or explicit references to this term ("bon sens")
*figures: Should specifically refer to statistics or other quantitative data
*principles: Should refer to rules-based standards, i.e. rule of law
*testimony: Should refer to anecdotes related the experience of others, i.e. constituency members

<figure_of_speech>
*metaphor: Should be a deliberate, original metaphor and not a set expression in French. Typically: Not a metaphor: "se battre contre un système", "lettre morte", "déserts médicaux." Metaphor: "vider le verre au même rythme qu’on le remplit"
*antithesis
*apostrophe
*hyperbole
*enumeration
*repetition
*antithesis
*litote
*aposiopesis
*synecdoche
*apophasis
*anaphora
*allegory
*polysyndeton

<debate_adherence>
*adherence: Should refer to instances that explicitly encourage adherence to debate protocol or that emphasize "cordiality" ("cher collèege"). Not simply the absence of "negative" tones or disruptive debate behavior
*confrontational: Instances that confront the arguments or behavior of another specific person or group present in the debate
*maintaining order
*digression: Speech acts that diverge from the topic at hand or introduce new elements in unsanctioned ways, i.e. side comments (that do not cross the line into insults)
*disruption: Speech acts that break the flow and norms of parliamentary debates and that are likely to destabilize the listeners significantly, notably in the form of insults

<argumentative_structure>
*problem-solution: Explaining, reasoning, and illustrating why a particular issue needs discussions and/or why a particular solution needs to be applied
*direct accusation: Should refer to instances where an individual speaker or group is explicitly attacked/criticized pointedly
*call to action: Should refer to an encouragement to take specific political action or to change opinion/approach. Does not refer to parliamentary procedures (call to vote)
*counter-argumentation: Contradicting, responding to, or criticizing the position of someone else, without going into personal attacks
*reaction: Should explicitly make reference to someone else's contribution in the debate (positive or negative)

<performative_act>
*give an opinion
*clarification: also include explaining government's position
*announce vote result
*support an amendment
*recommend a vote
*give the floor
*request an opinion
*submit an amendment
*call for order
*request withdrawal of amendment
*call to vote
*complaint
*announce agenda (agenda here in the sense of "timetable")
*suspend the session
*resume the session
*open the session
*announce amendments
*announce vote result

<text_editing>
If applicable list here all the editing suggestions made for the text currently being discussed. Use standard formula:
*add ("[text to add]")
*remove ("[text to remove]")
*change ("[text to change]")

Typical detailed example:
<sentence id="3531950_8">
<epistemic_claim>common sense</epistemic_claim>
<epistemic_claim>testimony/epistemic_claim>
<debate_adherence>disruption</debate_adherence>
<argumentative_structure>direct accusation</argumentative_structure>
<text_editing>add ("3000 ans d'histoire de France")</text_editing>
<figure_of_speech>apophasis ("Je n'évoquerais même pas votre proximité avec des antisémites notoires")</figure_of_speech>
<performative_act>complaint</performative_act>
</sentence>

Conversely this sentence was really short. It's better to keep it individual but you can dispense with most fields:

<sentence id="3531950_1">
<figure_of_speech>allegory ("La République, cette vieille dame respectable")</figure_of_speech>
</speech>

Notice that during this annotation phase you NEVER provide the sentences, just the annotation and their ids.

Before annotating each speech, you can provide a general analysis that may help you out to clarify inteconnected patterns of meaning across sentences.

### General analysis ###
[Broad analysis/recontextualization of the entire speech]

### Sentences ###
[The speech decomposed into individual sentences]

### Annotation ###
[The final annotation using the standard fields WITHOUT the sentences]
"""
    complete_prompt = re.sub("\n ", "\n", complete_prompt)
    return complete_prompt

def save_completion(entry, completion, index):
    # Prepare data to save
    data = {
        "chunk_id": entry["chunk_id"],
        "speech_id": entry["speech_id"],
        "speech_original": entry["speech_original"],
        "completion": completion,
        "timestamp": datetime.now().isoformat()
    }

    # Create filename using search_id and index
    filename = f"{output_dir}/completion_{entry['speech_id']}.json"

    # Save to JSON file
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return filename

# Process each entry and get completion from Claude
for index, entry in result.iterrows():
    if 1==1:
        filename = f"{output_dir}/completion_{entry['speech_id']}.json"

        if os.path.exists(filename):
            print(filename + " exists already.")
        else:
            summary = entry["speech_original"]
            prompt = define_prompt(summary)

            completion_text = generate_gemini_completion(prompt)

            # Save the completion to a JSON file
            filename = save_completion(entry, completion_text, index)
            print(f"Saved completion {index + 1} to {filename}")

    else:
        print(f"Error processing entry {index + 1}: {str(e)}")
        continue

print("\nProcessing complete!")
