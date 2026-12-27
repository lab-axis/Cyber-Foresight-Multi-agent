# PTs Extraction
This is a Python implementation for the two algorithms called Extractive-GPT (**E-GPT**) and Direct-GPT (**D-GPT**). Both algorithms return the list of pertinent technologies (PTs), which are relevant to a given cyber-attack through interacting with a GPT model (gpt-3.5-turbo-instruct). The algorithm E-GPT does so by first collecting research abstracts from Elsevier's database and then prompting GPT to extract the PTs from these abstracts, followed by ranking the answers. The algorithm D-GPT asks GPT a direct question (e.g., What are the PTs relevant to the given attack?). Both algorithms filter out unwanted terms. These terms are stored in the file *excluded_keywords.txt*. Within the prompt, the GPT model is given an example of a question and its corresponding answer to enhance its performance.

## E-GPT
The implementation for the algorithm E-GPT is provided in the file **E_GPT.py**. The output is appended to the file **E_GPT.txt**. The script also reads the files *solution_synonyms.txt* (synonyms of the word solution), *abs0.txt* and *abs1.txt* (the abstracts of the two examples within the prompt).

## D-GPT
The implementation for the algorithm D-GPT is provided in the file **D_GPT.py**. The output is appended to the file **D_GPT.txt**.

## Notes/Requirements
For running **E_GPT.py** and **D_GPT.py**, the OpenAI key should be assigned to `openai.api_key` near the beginning of each script. Also, for Elsevier API to be accessed by **E_GPT.py**, you should obtain Elsevier key and place it in the file **config.json**. In addition to the packages in **Data_Preparation/requirements.txt**, the scripts need `openai` (a version before 1.0) and `wandb`.
