# youtube-trends-tracker

Collects daily YouTube trending video metadata via GitHub Actions, appends each snapshot to `data/trending_history.csv`, and includes a Google Colab notebook (`analyze_trends.ipynb`) to cluster topics and track emerging trends with BERTopic on a GPU.

## Setup

### 1. Add your YouTube Data API key
1. Create a YouTube Data API v3 key in Google Cloud Console.
2. In your GitHub repository, open **Settings -> Secrets and variables -> Actions -> New repository secret**.
3. Name the secret `YOUTUBE_API_KEY` and paste your API key.

### 2. Enable workflow write permissions
1. Open **Settings -> Actions -> General**.
2. Under **Workflow permissions**, select **Read and write permissions** and click **Save**.

### 3. Configure username and region
- In `analyze_trends.ipynb`, replace `YOUR_USERNAME` in `CSV_URL` with your GitHub username.
- In `.github/workflows/daily_collect.yml`, set `REGION_CODE` to your target ISO 3166-1 alpha-2 country code (for example, `US`, `GB`, `JP`, or `PH`). You can also set `MAX_VIDEOS` (defaults to `200`).

### 4. Trigger the first snapshot manually
1. Open the **Actions** tab in your GitHub repository.
2. Select **Collect YouTube Trending** and click **Run workflow**.
3. After the run finishes, confirm `data/trending_history.csv` was created and committed. Subsequent runs execute automatically every day at `00:00 UTC`.

### 5. Run topic clustering in Google Colab
1. Open `analyze_trends.ipynb` in Google Colab (for example, via `https://colab.research.google.com/github/YOUR_USERNAME/youtube-trends-tracker/blob/main/analyze_trends.ipynb`).
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells. If your repository is private, uncomment the `GITHUB_TOKEN` block in cell 2 and store a GitHub personal access token in Colab Secrets.
