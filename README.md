![Python](https://img.shields.io/badge/Python-3.12-blue)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![License](https://img.shields.io/badge/license-MIT-green)

# Transfer Value Predictor

Machine learning application that predicts the **market value of football strikers** in Europe's top 5 leagues (Premier League, La Liga, Serie A, Ligue 1, Bundesliga).

The project scrapes player statistics from **FBref** and market values from **Transfermarkt**, trains a regression model, and provides a small **web interface for predictions**.

## Features

- Web scraping of player statistics from FBref and market values from Transfermarkt
- Data storage using **Azure Cosmos DB (MongoDB API)**
- Machine learning model using **Scikit-learn (Gradient Boosting Regressor)**
- Simple **Flask web interface** for market value predictions
- Docker container for easy deployment

## Tech Stack

- **Python**
- **Flask**
- **Scikit-learn**
- **Pandas / NumPy**
- **BeautifulSoup / Requests**
- **MongoDB (Azure Cosmos DB)**
- **Azure Blob Storage**
- **Docker**
- **Bootstrap**

## Setup

Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Scrape the data:
```bash
python scraping.py
```

Train the model:
```bash
cd model
python model.py -u 'mongodb+srv://<user>:<password>@your-cluster.mongodb.net' -d 'players' -c 'players'
```

Start the web application:
```bash
cd backend
flask --app service run
```

Open:
```bash
http://localhost:5000
```

## Docker
Build and run the container:
```bash
docker build -t transfervalue .
docker run -p 9001:80 transfervalue
```

Open your browser to `http://localhost:9001` to access the prediction interface.

## Model

The application uses a Gradient Boosting Regressor trained on historical player data.

Input features include:

- age
- minutes played
- goals
- assists
- expected goals (xG)
- expected assists (xAG)
- progressive passes / carries

The model predicts a player's estimated transfer market value in euros.

## Data Sources

- FBref – football performance statistics
- Transfermarkt – estimated market values

## What I Learned

- Building an end-to-end machine learning pipeline
- Web scraping structured sports statistics
- Training regression models with Scikit-learn
- Building a Flask API with a simple frontend
- Deploying applications with Docker and Azure services

## License

MIT License