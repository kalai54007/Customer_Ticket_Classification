# Customer Support Ticket Classification

Route English support tickets to **10 departments** using a FastAPI endpoint. Each prediction includes a department, a confidence score and a flag for human review.

## Example prediction

> I was charged twice for my monthly subscription. Please refund the extra payment.

| Predicted department | Confidence | Manual review |
| --- | ---: | --- |
| Billing and Payments | 80.01% | No |

This result comes from a Swagger UI request to the local **TF-IDF + Logistic Regression** service. The confidence score applies to this ticket alone.

## How it works

1. **Clean the ticket.** Combine the subject and body, normalize whitespace and replace URLs and email addresses with placeholders. Keep error codes and words such as “not”.
2. **Predict the department.** The saved TF-IDF pipeline converts the text into word and phrase features. Logistic Regression scores all ten departments.
3. **Flag uncertain cases.** Return the highest-scoring department. If its score falls below the threshold in `routing.json` (70% by default), set `manual_review` to `true`.

## Model training

The notebook uses [Tobi-Bueck’s Customer Support Tickets dataset](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The multilingual file contains 20,000 tickets, including 11,923 in English. The target is the department recorded in `queue`. Agent replies and tags are excluded to avoid leaking the answer.

After removing duplicate tickets and conflicting labels, the notebook splits the data into **80% training, 10% validation and 10% testing**. The split preserves department proportions. Only the training set is used to learn the vocabulary and calculate class weights.

| Model | Training approach |
| --- | --- |
| TF-IDF + Logistic Regression | Compare standard and balanced class weights for single words and word pairs. |
| BiLSTM | Learn word embeddings and read each ticket in both directions. |
| DistilBERT | Fine-tune a pretrained transformer using weighted cross-entropy. |

### Evaluation

The notebook selects the model with the highest **validation macro F1**, giving each department equal weight. It reloads the selected model and evaluates it on the held-out test set.

- **`validation.csv`** compares macro precision, recall, F1 and median and 95th-percentile inference latency.
- **`test_report.csv`** reports precision, recall, F1 and support by department.
- **`misclassified.csv`** lists mistakes with the expected label, prediction and confidence score.

## Run the API locally

The local server requires Python, `main.py`, `requirements.txt` and the exported Logistic Regression model. If you already have the model, skip training.

To generate the model, run `Customer_Support_Ticket_Classification.ipynb` in Google Colab with a GPU and download `ticket_results.zip`. Check that `routing.json` identifies TF-IDF + Logistic Regression. A neural model requires the matching loader from the notebook.

### 1. Arrange the files

Extract the entire `model` folder next to `main.py`. Keep both model files from the same training run.

```text
Customer_Ticket_Classification/
├── main.py
├── requirements.txt
└── model/
    ├── classifier.joblib
    └── routing.json
```

### 2. Start the server

Run these commands in Windows PowerShell from the project directory. Use the same scikit-learn version as the training environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Keep the terminal open. Visit [Swagger UI](http://127.0.0.1:8000/docs) to test the server. Press **Ctrl+C** to stop it.

### 3. Send a ticket

In Swagger UI, open **POST /predict** and select **Try it out**. In Postman, use `POST http://127.0.0.1:8000/predict` and choose **Body → raw → JSON**.

#### Request

```json
{
  "text": "I was charged twice for my monthly subscription. Please refund the extra payment."
}
```

#### Observed response · HTTP 200

```json
{
  "ticket": "I was charged twice for my monthly subscription. Please refund the extra payment.",
  "predicted_category": "Billing and Payments",
  "confidence_score": 0.8001,
  "confidence_percentage": "80.01%",
  "manual_review": false
}
```

A missing or blank `text` field returns **HTTP 422**. To check the model name and department count, open [GET /](http://127.0.0.1:8000/).
