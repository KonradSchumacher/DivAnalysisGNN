import os
os.environ["OMP_NUM_THREADS"] = "1"
import warnings
# Gezielt genau diese KMeans-Warnung stummschalten
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*KMeans is known to have a memory leak on Windows.*"
)
import pandas as pd
import yfinance as yf
import numpy as np
from typing import Optional, Union, Literal
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.cluster import KMeans
import random
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from scipy.spatial.distance import cdist
###########################################################################################################################################
class PriceData:
    @staticmethod
    def fetch_close_prices(ticker_list, start, end):
        """Lädt wöchentliche Schlusskurse für eine Liste von Tickern herunter."""
        df = yf.download(
            ticker_list,
            interval='1d',
            start=start,     
            end=end,
            auto_adjust=True,
            keepna=True,
            prepost=False,
            progress=False,
        )

        # MultiIndex / Single-Ticker Absicherung für Spaltenzugriff
        if isinstance(df.columns, pd.MultiIndex):
            close_prices = df["Close"].copy()
        else:
            close_prices = df[["Close"]].copy()

        return close_prices
    @staticmethod
    def to_weekly_close(daily_close, week_anchor="W-FRI"):
        """Aggregiert täglich -> wöchentlich. last() nimmt den letzten gültigen Kurs der Woche,
        ist die ganze Woche NaN, bleibt NaN (kein Forward-Fill => keine künstlichen 0%-Renditen)."""
        weekly = daily_close.resample(week_anchor).last()
        # Unvollständige letzte Woche verwerfen (Toleranz 1 Tag für Feiertage am Freitag)
        gap_days = (weekly.index[-1] - daily_close.index.max()).days
        if gap_days >= 2:
            weekly = weekly.iloc[:-1]
        return weekly
    @staticmethod
    def to_monthly_close(daily_close, month_anchor="M"):
        """Aggregiert täglich -> monatlich. last() nimmt den letzten gültigen Kurs des Monats,
        ist der ganze Monat NaN, bleibt NaN (kein Forward-Fill => keine künstlichen 0%-Renditen)."""
        #Nimmt den letzten verfügbaren Kurs im Monat. Wenn ganzer Monat NaN dann auch da NaN
        monthly = daily_close.resample(month_anchor).last()
        # Unvollständigen laufenden Monat verwerfen (Toleranz 4 Tage für Feiertage/Wochenenden am Monatsende) Nur für letzten Monat in der Zeitreihe
        gap_days = (monthly.index[-1] - daily_close.index.max()).days
        if gap_days >= 5:
            monthly = monthly.iloc[:-1]
        return monthly
    @staticmethod
    def prepare_weekly_returns(weekly_close, max_nan_pct, log_returns=False):
        nan_share = weekly_close.isna().mean()
        valid = nan_share[nan_share <= max_nan_pct].index
        px = weekly_close[valid].where(weekly_close[valid] > 0)

        if log_returns:
            returns = np.log(px).diff()
        else:
            returns = px.pct_change(fill_method=None)   # kein implizites ffill

        returns = returns.replace([np.inf, -np.inf], np.nan)
        valid_dates = returns.dropna(how="all").index
        returns = returns.loc[valid_dates]
        px = px.loc[valid_dates]
        print(f"Eingangs-Ticker:          {weekly_close.shape[1]}")
        print(f"Nutzbare Ticker nach {max_nan_pct} Filterung: {returns.shape[1]}")
        return (returns, px)

    @classmethod
    def execute(cls, tickers, start, end, max_nan_pct, log_returns=False):
        if isinstance(tickers, str):
            ticker_list = [tickers]
        elif hasattr(tickers, "tolist"):
            ticker_list = tickers.tolist()
        else:
            ticker_list = list(tickers)

        daily = cls.fetch_close_prices(ticker_list, start, end)
        weekly = cls.to_weekly_close(daily)
        monthly = cls.to_monthly_close(daily)
        return cls.prepare_weekly_returns(weekly, max_nan_pct), cls.prepare_weekly_returns(monthly, max_nan_pct)
    
###########################################################################################################################################
class DistanceMetrics:
    def cosine_sim(embeddings, entitycodes):
        sim_matrix = cosine_similarity(embeddings)
        df_sim = pd.DataFrame(sim_matrix, index=entitycodes, columns=entitycodes)
        return df_sim

    def euclidean_dist(embeddings, entitycodes):
        euc_matrix = euclidean_distances(embeddings)
        df_euc = pd.DataFrame(euc_matrix, index=entitycodes, columns=entitycodes)
        return df_euc

###########################################################################################################################################
class PortfolioSelection:
    


    @staticmethod
    def select_consensus_core_portfolio(
        embeddings: np.ndarray,
        entities: list,
        available_companies: list,
        n_assets: int = 30,
        n_consensus_runs: int = 50,
        subsample_frac: float = 0.8,
        core_k_neighbors: int = 10,
        base_method: Literal["kmeans", "agglomerative"] = "kmeans",
        random_state: Optional[int] = 42,
        use_cosine: bool = True,
        center_embeddings: bool = True,
    ) -> list:
        """
        Bildet über `n_consensus_runs` Subsamples (jeweils `subsample_frac` der Firmen)
        eine Co-Association-Matrix C_ij, clustert die Konsens-Distanz D_ij = 1 - C_ij
        deterministisch via Average-Linkage und wählt pro Cluster den Density-Core-Medoid.
        """
        embeddings = np.asarray(embeddings, dtype=float)
        emb_df = pd.DataFrame(embeddings, index=list(entities))

        valid_companies = [c for c in emb_df.index if c in set(available_companies)]
        if len(valid_companies) < n_assets:
            raise ValueError(f"Nur {len(valid_companies)} Firmen verfügbar, aber {n_assets} angefordert.")

        sub_emb = emb_df.loc[valid_companies]
        X = sub_emb.values.copy()
        N = len(X)

        # 1. Vorverarbeitung (identisch zu select_density_core_portfolio)
        if center_embeddings:
            X = X - X.mean(axis=0, keepdims=True)
        if use_cosine:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X = X / norms

        # 2. Co-Association-Zähler initialisieren
        rng = np.random.default_rng(random_state)
        co_assoc = np.zeros((N, N), dtype=np.float32)
        co_sampled = np.zeros((N, N), dtype=np.float32)
        sub_size = max(n_assets + 1, int(round(N * subsample_frac)))

        for run in range(n_consensus_runs):
            sub_idx = rng.choice(N, size=sub_size, replace=False)
            X_sub = X[sub_idx]

            if base_method == "kmeans":
                labels = KMeans(
                    n_clusters=n_assets,
                    init="k-means++",
                    n_init=5,
                    random_state=int(rng.integers(0, 1_000_000)),
                ).fit_predict(X_sub)
            else:
                labels = AgglomerativeClustering(n_clusters=n_assets, linkage="ward").fit_predict(X_sub)

            # Paare im Subsample zählen (vektorisiert)
            same_cluster = (labels[:, None] == labels[None, :]).astype(np.float32)
            co_assoc[np.ix_(sub_idx, sub_idx)] += same_cluster
            co_sampled[np.ix_(sub_idx, sub_idx)] += 1.0

        # 3. Konsens-Ähnlichkeit & Konsens-Distanz berechnen
        C = np.divide(co_assoc, co_sampled, out=np.zeros_like(co_assoc), where=co_sampled > 0)
        np.fill_diagonal(C, 1.0)
        D = 1.0 - C

        # 4. Finales deterministisches Clustering auf der Konsens-Distanzmatrix
        final_labels = AgglomerativeClustering(
            n_clusters=n_assets,
            metric="precomputed",
            linkage="average",
        ).fit_predict(D)

        # 5. Density-Core-Medoid pro Cluster anhand der Konsens-Distanz D bestimmen
        selected = []
        for cluster_id in range(n_assets):
            members_idx = np.where(final_labels == cluster_id)[0]
            m_size = len(members_idx)
            if m_size == 0:
                continue
            if m_size == 1:
                selected.append(sub_emb.index[members_idx[0]])
                continue

            D_cluster = D[np.ix_(members_idx, members_idx)]
            k_eff = min(core_k_neighbors, m_size - 1)
            sorted_dists = np.sort(D_cluster, axis=1)[:, 1 : k_eff + 1]
            mean_knn_dist = sorted_dists.mean(axis=1)

            core_local_idx = members_idx[np.argmin(mean_knn_dist)]
            selected.append(sub_emb.index[core_local_idx])

        return selected

    @staticmethod
    def select_density_core_portfolio(
        embeddings: np.ndarray,
        entities: list,
        available_companies: list,
        n_assets: int = 30,
        core_k_neighbors: int = 10,
        clustering_method: Literal["kmeans", "agglomerative"] = "kmeans",
        random_state: Optional[int] = None,
        use_cosine: bool = True,
        center_embeddings: bool = True,
    ) -> list:
        """
        Clustert die investierbaren Unternehmen in `n_assets` Cluster und wählt aus jedem
        Cluster den 'Density-Core-Medoid': jenes Unternehmen, das die geringste
        durchschnittliche Distanz zu seinen `core_k_neighbors` engsten Nachbarn im selben
        Cluster aufweist.

        Parameters
        ----------
        embeddings : np.ndarray
            Embedding-Matrix (N_total, d).
        entities : list
            EntityCodes passend zu den Zeilen von `embeddings`.
        available_companies : list
            Investierbare Unternehmen (z. B. nach ex-ante Qualitätsfilter).
        n_assets : int
            Anzahl der Cluster und damit der ausgewählten Portfolio-Assets.
        core_k_neighbors : int
            Anzahl der nächsten Nachbarn innerhalb des Clusters zur Dichtebestimmung.
        clustering_method : {"kmeans", "agglomerative"}
            "kmeans" (k-means++) oder "agglomerative" (deterministisches Ward-Clustering).
        random_state : int, optional
            Seed für KMeans (wird bei "agglomerative" ignoriert).
        use_cosine : bool
            L2-Normierung auf die Einheitssphäre (euklidische Distanz ~ Kosinus-Distanz).
        center_embeddings : bool
            Zieht vor der L2-Normierung den Querschnitts-Mittelwert ab, um globale Raumdrifts
            zwischen Trainingsläufen zu stabilisieren.
        """
        embeddings = np.asarray(embeddings, dtype=float)
        emb_df = pd.DataFrame(embeddings, index=list(entities))

        valid_companies = [c for c in emb_df.index if c in set(available_companies)]
        if len(valid_companies) < n_assets:
            raise ValueError(
                f"Nur {len(valid_companies)} übereinstimmende Unternehmen verfügbar, "
                f"aber {n_assets} angefordert."
            )

        sub_emb = emb_df.loc[valid_companies]
        if sub_emb.index.duplicated().any():
            raise ValueError("Doppelte EntityCodes in embeddings/entities gefunden.")

        X = sub_emb.values.copy()

        # 1. Optionale Querschnitts-Zentrierung (verankert Schwerpunkt im Ursprung)
        if center_embeddings:
            X = X - X.mean(axis=0, keepdims=True)

        # 2. Optionale L2-Normierung auf die Einheitssphäre
        if use_cosine:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X = X / norms

        # 3. Clustering durchführen
        if clustering_method == "kmeans":
            clusterer = KMeans(
                n_clusters=n_assets,
                init="k-means++",
                random_state=random_state,
                n_init=100,
            )
            cluster_labels = clusterer.fit_predict(X)
        elif clustering_method == "agglomerative":
            clusterer = AgglomerativeClustering(n_clusters=n_assets, linkage="ward")
            cluster_labels = clusterer.fit_predict(X)
        else:
            raise ValueError(f"Unbekannte clustering_method: {clustering_method}")

        # 4. Pro Cluster den Density-Core-Medoid bestimmen
        selected = []
        for cluster_id in range(n_assets):
            members_idx = np.where(cluster_labels == cluster_id)[0]
            m_size = len(members_idx)
            if m_size == 0:
                continue
            if m_size == 1:
                selected.append(sub_emb.index[members_idx[0]])
                continue

            X_cluster = X[members_idx]
            # Paarweise Distanzmatrix innerhalb des Clusters: (m_size, m_size)
            dist_mat = cdist(X_cluster, X_cluster, metric="euclidean")

            # k engste Nachbarn (ohne den Punkt selbst -> Index 1 bis k_eff)
            k_eff = min(core_k_neighbors, m_size - 1)
            sorted_dists = np.sort(dist_mat, axis=1)[:, 1 : k_eff + 1]
            mean_knn_dist = sorted_dists.mean(axis=1)

            # Punkt mit kleinster mittlerer Distanz zu seinen k engsten Nachbarn
            core_local_idx = members_idx[np.argmin(mean_knn_dist)]
            selected.append(sub_emb.index[core_local_idx])

        if len(selected) < n_assets:
            raise ValueError(
                f"Nur {len(selected)} von {n_assets} Clustern waren nicht-leer."
            )

        return selected
    @staticmethod
    def select_farthest_portfolio_rand(
        dist_matrix: pd.DataFrame, 
        available_companies: list, 
        n_assets: int = 15,
        random_state: Optional[int] = None
    ) -> list:
        """Wählt n_assets Firmen aus, die im Latent Space maximal zueinander beabstandet sind
        (Farthest Point Sampling / Greedy Max-Min Diversity).

        Wenn random_state gesetzt ist, wird die Startfirma zufällig gewählt.
        """
        # 1. Schnittmenge bilden
        valid_companies = [
            c for c in dist_matrix.index if c in set(available_companies)
        ]

        if len(valid_companies) < n_assets:
            raise ValueError(
                f"Nur {len(valid_companies)} übereinstimmende Unternehmen verfügbar, "
                f"aber {n_assets} angefordert."
            )

        # Distanzmatrix beschränken
        sub_dist_df = dist_matrix.loc[valid_companies, valid_companies]
        matrix = sub_dist_df.values
        companies = sub_dist_df.index.tolist()

        # Random Generator initialisieren
        rng = np.random.default_rng(random_state)

        # 2. Start-Strategie festlegen:
        if random_state is not None:
            # A) Zufällige erste Firma auswählen
            first_idx = rng.choice(len(companies))
            
            # B) Die zweite Firma ist diejenige mit der größten Distanz zur ersten
            second_idx = np.argmax(matrix[first_idx])
            selected_indices = [first_idx, second_idx]
        else:
            # C) Determinastisch: Das Paar mit der absolut größten Distanz
            first_pair_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
            selected_indices = [first_pair_idx[0], first_pair_idx[1]]

        # 3. Schrittweise weitere Firmen hinzufügen (Max-Min Kriterium)
        while len(selected_indices) < n_assets:
            # Distanzen aller Firmen zu den bereits ausgewählten Firmen
            sub_matrix = matrix[:, selected_indices]

            # Für jede Firma den Mindestabstand zur nächsten bereits gewählten Firma finden
            min_distances_to_selected = np.min(sub_matrix, axis=1)

            # Bereits gewählte Firmen maskieren (Distanzen auf -1 setzen)
            #min_distances_to_selected[selected_indices] = -1.0
            min_distances_to_selected[selected_indices] = -np.inf
            # Die Firma mit dem größten Mindestabstand auswählen
            next_idx = np.argmax(min_distances_to_selected)
            selected_indices.append(next_idx)

        return [companies[i] for i in selected_indices]
    
    def random_portfolio(num_assets, returns):
        random_portfolio = random.sample(list(returns.columns), k=num_assets)
        return random_portfolio


    @staticmethod
    def select_cluster_diverse_portfolio(
        embeddings: np.ndarray,
        entities: list,
        available_companies: list,
        n_per_cluster: int = 1,
        n_assets: int = 10,
        random_state: Optional[int] = None,
        use_cosine: bool = False,
    ) -> list:
        """
        Wählt n_assets Firmen so, dass sie aus n_assets verschiedenen Clustern im
        Embedding-Raum kommen (KMeans, ein Cluster pro Asset) - Alternative zum
        Greedy-Max-Min-Ansatz in select_farthest_portfolio_rand.

        Wichtig: Das Clustering wird AUSSCHLIESSLICH auf den Embeddings der Firmen
        berechnet, die in available_companies vorkommen - nicht auf allen
        Embeddings. Sonst würde die Cluster-Struktur von Firmen mitgeformt, die
        ohnehin nie wählbar sind (z.B. fehlende Kursdaten), und die Cluster
        würden nicht mehr zur tatsächlich handelbaren Menge passen.

        use_cosine: L2-normiert die Embeddings vor dem Clustering (Spherical
        KMeans) - approximiert Cosine-basiertes Clustering mit Standard-KMeans.
        """
        embeddings = np.asarray(embeddings, dtype=float)
        emb_df = pd.DataFrame(embeddings, index=list(entities))

        valid_companies = [c for c in emb_df.index if c in set(available_companies)]
        if len(valid_companies) < n_assets:
            raise ValueError(
                f"Nur {len(valid_companies)} übereinstimmende Unternehmen verfügbar, "
                f"aber {n_assets} angefordert."
            )

        sub_emb = emb_df.loc[valid_companies]
        if sub_emb.index.duplicated().any():
            raise ValueError("Doppelte EntityCodes in embeddings/entities gefunden.")

        X = sub_emb.values
        if use_cosine:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # Nullvektoren defensiv abfangen
            X = X / norms

        kmeans = KMeans(n_clusters=n_assets, init='k-means++', random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(X)

        cluster_pools_medoid = []
        cluster_pools_density = []
        core_k = 10
        for cluster_id in range(n_assets):
            members_idx = np.where(cluster_labels == cluster_id)[0]
            m_size = len(members_idx)
            if m_size == 0:
                continue
            X_c = X[members_idx]
            # 1. Bisheriger Zentroid-Medoid
            centroid = kmeans.cluster_centers_[cluster_id]
            dists_to_centroid = np.linalg.norm(X_c - centroid, axis=1)
            nearest_medoid = np.argsort(dists_to_centroid)[:n_per_cluster]
            cluster_pools_medoid.append(sub_emb.index[members_idx[nearest_medoid]].tolist())
            if m_size == 1:
                cluster_pools_density.append(sub_emb.index[members_idx[:1]].tolist())
            else:
                dist_mat = cdist(X_c, X_c, metric="euclidean")
                k_eff = min(core_k, m_size - 1)
                mean_knn = np.sort(dist_mat, axis=1)[:, 1 : k_eff + 1].mean(axis=1)
                nearest_density = np.argsort(mean_knn)[:n_per_cluster]
                cluster_pools_density.append(sub_emb.index[members_idx[nearest_density]].tolist())


        if len(cluster_pools_medoid) < n_assets:
            raise ValueError(
                f"Nur {len(cluster_pools_medoid)} von {n_assets} Clustern waren nicht-leer."
            )

        if n_per_cluster == 1:
            return (
                [pool[0] for pool in cluster_pools_medoid],
                [pool[0] for pool in cluster_pools_density],
            )
        return cluster_pools_medoid, cluster_pools_density
    @staticmethod
    def pick_best_return_per_cluster(
        cluster_pools: list[list],
        ret_predictions: Union[pd.Series, dict, np.ndarray],
        entities: Optional[list] = None,
    ) -> list:
        """
        Wählt aus jedem Cluster-Kandidatenpool das Unternehmen mit der höchsten
        vorhergesagten Rendite (`ret_predictions`) aus.

        Parameters
        ----------
        cluster_pools : list[list]
            Rückgabe von `select_cluster_candidates(..., n_per_cluster > 1)`.
        ret_predictions : pd.Series | dict | np.ndarray
            Vorhergesagte Renditen (`out["ret_pred"]`). Falls ein NumPy-Array/Tensor
            übergeben wird, muss `entities` in derselben Reihenfolge mitgegeben werden.
        entities : list, optional
            EntityCodes passend zu `ret_predictions`, falls kein Series/Dict übergeben wird.
        """
        if isinstance(ret_predictions, pd.Series):
            score_series = ret_predictions
        elif isinstance(ret_predictions, dict):
            score_series = pd.Series(ret_predictions)
        else:
            if entities is None:
                raise ValueError("`entities` muss angegeben werden, wenn `ret_predictions` ein Array ist.")
            score_series = pd.Series(np.asarray(ret_predictions, dtype=float).ravel(), index=list(entities))

        selected_portfolio = []
        for pool in cluster_pools:
            if not pool:
                continue
            pool_scores = score_series.reindex(pool).dropna()
            if pool_scores.empty:
                # Fallback: erster Kandidat (nächster zum Cluster-Zentrum)
                selected_portfolio.append(pool[0])
            else:
                selected_portfolio.append(pool_scores.idxmax())

        return selected_portfolio
    @staticmethod
    def select_agglomerative_diverse_portfolio(
        embeddings: np.ndarray,
        entities: list,
        available_companies: list,
        n_assets: int = 10,
        random_state: Optional[int] = None,  # Für Signatur-Kompatibilität (Agglomerative ist deterministisch)
        use_cosine: bool = False,
        linkage: str = "average",
    ) -> list:
        """
        Wählt n_assets Firmen mittels Hierarchischem / Agglomerative Clustering.
        Wählt pro Cluster das Medoid (den repräsentativsten Datenpunkt mit dem 
        minimalen kumulierten Abstand zu allen anderen Cluster-Mitgliedern).
        use_cosine: Verwendet Cosine Distance als Metrik für das Hierarchische Clustering.
                    Andernfalls wird Euklidische Distanz verwendet.
        linkage: Linkage-Kriterium ('average', 'complete', 'single').
        """
        embeddings = np.asarray(embeddings, dtype=float)
        emb_df = pd.DataFrame(embeddings, index=list(entities))

        valid_companies = [c for c in emb_df.index if c in set(available_companies)]
        if len(valid_companies) < n_assets:
            raise ValueError(f"Nur {len(valid_companies)} übereinstimmende Unternehmen verfügbar, " f"aber {n_assets} angefordert.")
        sub_emb = emb_df.loc[valid_companies]
        if sub_emb.index.duplicated().any():
            raise ValueError("Doppelte EntityCodes in embeddings/entities gefunden.")

        X = sub_emb.values
            
        if use_cosine:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # Nullvektoren defensiv abfangen
            X = X / norms
        
        clustering = AgglomerativeClustering(
            n_clusters=n_assets,
            metric="euclidean",
            linkage=linkage,
        )
        cluster_labels = clustering.fit_predict(X)
        core_k = 10
        selected_medoid, selected_density = [], []
        for cluster_id in range(n_assets):
            members_idx = np.where(cluster_labels == cluster_id)[0]
            m_size = len(members_idx)
            if m_size == 0:
                continue
            sub_dists = euclidean_distances(X[members_idx])
            # Medoid bestimmen: Punkt mit minimaler Distanzsumme zu allen Cluster-Mitgliedern

            medoid_local_idx = members_idx[np.argmin(sub_dists.sum(axis=1))]
            selected_medoid.append(sub_emb.index[medoid_local_idx])
            if m_size == 1:
                selected_density.append(sub_emb.index[members_idx[0]])
            else:
                k_eff = min(core_k, m_size - 1)
                mean_knn = np.sort(sub_dists, axis=1)[:, 1 : k_eff + 1].mean(axis=1)
                density_local_idx = members_idx[np.argmin(mean_knn)]
                selected_density.append(sub_emb.index[density_local_idx])

        if len(selected_medoid) < n_assets:
            raise ValueError(
                f"Nur {len(selected_medoid)} von {n_assets} Clustern waren nicht-leer - "
                "ungewöhnlich, ggf. n_assets relativ zur verfügbaren Firmenzahl zu hoch."
            )
        return selected_medoid, selected_density

    @staticmethod
    def select_gmm_diverse_portfolio(
        embeddings: np.ndarray,
        entities: list,
        available_companies: list,
        n_assets: int = 10,
        random_state: Optional[int] = None,
        use_cosine: bool = False,
        covariance_type: str = "full",
    ) -> list:
        """
        Wählt n_assets Firmen mittels Gaussian Mixture Model (GMM) Clustering.
        
        Wählt pro Cluster die Firma mit der höchsten Zugehörigkeitswahrscheinlichkeit 
        (Posterior Probability) für die jeweilige Gauß-Komponente.
        
        use_cosine: L2-normiert die Embeddings vor dem Fitting, um reine Winkel-
                    Unterschiede in der Gauß-Verteilung abzubilden.
        """
        embeddings = np.asarray(embeddings, dtype=float)
        emb_df = pd.DataFrame(embeddings, index=list(entities))

        valid_companies = [c for c in emb_df.index if c in set(available_companies)]
        if len(valid_companies) < n_assets:
            raise ValueError(
                f"Nur {len(valid_companies)} übereinstimmende Unternehmen verfügbar, "
                f"aber {n_assets} angefordert."
            )

        sub_emb = emb_df.loc[valid_companies]
        if sub_emb.index.duplicated().any():
            raise ValueError("Doppelte EntityCodes in embeddings/entities gefunden.")

        X = sub_emb.values
        if use_cosine:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # Nullvektoren defensiv abfangen
            X = X / norms

        gmm = GaussianMixture(
            n_components=n_assets,
            random_state=random_state,
            covariance_type=covariance_type,
            n_init=5,
        )
        cluster_labels = gmm.fit_predict(X)
        probs = gmm.predict_proba(X)  # Probabilities aller Punkte für alle Komponenten

        selected = []
        for cluster_id in range(n_assets):
            members_idx = np.where(cluster_labels == cluster_id)[0]
            if len(members_idx) == 0:
                continue

            # Wähle das Firmen-Mitglied mit der höchsten Posterior-Wahrscheinlichkeit
            best_member_local_idx = members_idx[np.argmax(probs[members_idx, cluster_id])]
            selected.append(sub_emb.index[best_member_local_idx])

        if len(selected) < n_assets:
            raise ValueError(
                f"Nur {len(selected)} von {n_assets} Clustern waren nicht-leer - "
                "ungewöhnlich, ggf. n_assets relativ zur verfügbaren Firmenzahl zu hoch."
            )
        return selected

class DiversificationAnalysis:
    def diversification_ratio(
        returns: pd.DataFrame,
        tickers: list,
    ):
        selected_tickers = list(tickers)
        actual_num_assets = len(selected_tickers)

        portfolio_returns = returns[selected_tickers]

        # Kovarianzmatrix (Σ) und Einzelvolatilitäten (σ) auf Jahresbasis (52 Wochen)
        cov_matrix_annual = portfolio_returns.cov() * 52
        volatilities_annual = portfolio_returns.std() * np.sqrt(52)

        # Gleichgewichtung (1 / N)
        weights = np.ones(actual_num_assets) / actual_num_assets

        # Gewichtiges Mittel der Einzelvolatilitäten (Zähler)
        weighted_vol_sum = np.dot(weights, volatilities_annual)

        # Portfolio-Gesamtvolatilität (Nenner)
        portfolio_variance = np.dot(weights.T, np.dot(cov_matrix_annual, weights))
        portfolio_volatility = np.sqrt(portfolio_variance)

        # Diversification Ratio
        diversification_ratio = weighted_vol_sum / portfolio_volatility

        return {
            "diversification_ratio": diversification_ratio,
            "portfolio_volatility_annual": portfolio_volatility,
            "weighted_avg_volatility_annual": weighted_vol_sum,
            "selected_tickers": selected_tickers,
        }
    def metrics(
    returns: pd.DataFrame,
    tickers: list,
    risk_free_rate: float = 0.0,
    ):
        selected_tickers = list(tickers)
        actual_num_assets = len(selected_tickers)

        portfolio_returns = returns[selected_tickers]

        # Kovarianzmatrix (Σ) und Einzelvolatilitäten (σ) auf Jahresbasis (52 Wochen)
        cov_matrix_annual = portfolio_returns.cov() * 52
        volatilities_annual = portfolio_returns.std() * np.sqrt(52)

        # Gleichgewichtung (1 / N)
        weights = np.ones(actual_num_assets) / actual_num_assets

        # Gewichtiges Mittel der Einzelvolatilitäten (Zähler)
        weighted_vol_sum = np.dot(weights, volatilities_annual)

        # Portfolio-Gesamtvolatilität (Nenner)
        portfolio_variance = np.dot(weights.T, np.dot(cov_matrix_annual, weights))
        portfolio_volatility = np.sqrt(portfolio_variance)

        # Diversification Ratio
        div_ratio = weighted_vol_sum / portfolio_volatility

        # --- Neu: Portfolio-Zeitreihe (wöchentlich, bei Rebalancing auf 1/N bzw. konstanten Gewichten) ---
        # Falls fehlende Einzelwerte vorkommen, werden Gewichte der handelbaren Titel pro Woche renormiert
        valid_mask = portfolio_returns.notna()
        dynamic_weights = valid_mask.div(valid_mask.sum(axis=1), axis=0).fillna(0.0)
        port_weekly_ret = (portfolio_returns.fillna(0.0) * dynamic_weights).sum(axis=1)

        # Annualisierte Rendite (geometrisch / CAGR über T Wochen)
        n_weeks = len(port_weekly_ret)
        wealth_index = (1.0 + port_weekly_ret).cumprod()
        total_return = wealth_index.iloc[-1] - 1.0
        annualized_return = (wealth_index.iloc[-1]) ** (52.0 / n_weeks) - 1.0 if n_weeks > 0 else np.nan

        # Annualisierte Sharpe Ratio
        sharpe_ratio = (
            (annualized_return - risk_free_rate) / portfolio_volatility
            if portfolio_volatility > 0
            else np.nan
        )

        # Maximum Drawdown (negativer Wert, z. B. -0.18 für -18 % Rückgang vom Höchststand)
        running_max = wealth_index.cummax()
        drawdowns = (wealth_index - running_max) / running_max
        max_drawdown = float(drawdowns.min())
        # --- Neu: Paarweise Korrelationen innerhalb des Portfolios ---
        corr_matrix = portfolio_returns.corr().to_numpy(dtype=float)
        triu_idx = np.triu_indices(actual_num_assets, k=1)
        pairwise_corrs = corr_matrix[triu_idx]
        pairwise_corrs = pairwise_corrs[np.isfinite(pairwise_corrs)]

        mean_pairwise_corr = float(np.mean(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        median_pairwise_corr = float(np.median(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        max_pairwise_corr = float(np.max(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        mean_abs_pairwise_corr = float(np.mean(np.abs(pairwise_corrs))) if len(pairwise_corrs) > 0 else np.nan

        return {
        "diversification_ratio": float(div_ratio),
        "portfolio_volatility_annual": float(portfolio_volatility),
        "weighted_avg_volatility_annual": float(weighted_vol_sum),
        "annualized_return": float(annualized_return),
        "total_return": float(total_return),
        "sharpe_ratio": float(sharpe_ratio),
        "max_drawdown": float(max_drawdown),
        "mean_pairwise_corr": mean_pairwise_corr,
        "median_pairwise_corr": median_pairwise_corr,
        "max_pairwise_corr": max_pairwise_corr,
        "mean_abs_pairwise_corr": mean_abs_pairwise_corr,
        "selected_tickers": selected_tickers,
        }

    def portfolio_correlation_metrics(
        returns: pd.DataFrame,
        tickers: list,
    ):
        selected_tickers = list(tickers)
        actual_num_assets = len(selected_tickers)

        portfolio_returns = returns[selected_tickers]

        # Paarweise Pearson-Korrelationsmatrix (N x N) auf den Evaluierungs-Renditen
        corr_matrix = portfolio_returns.corr().to_numpy(dtype=float)

        # Nur die oberen Dreieckselemente ohne Diagonale (N * (N - 1) / 2 eindeutige Paare)
        triu_idx = np.triu_indices(actual_num_assets, k=1)
        pairwise_corrs = corr_matrix[triu_idx]
        pairwise_corrs = pairwise_corrs[np.isfinite(pairwise_corrs)]

        mean_pairwise_corr = float(np.mean(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        median_pairwise_corr = float(np.median(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        std_pairwise_corr = float(np.std(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        min_pairwise_corr = float(np.min(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        max_pairwise_corr = float(np.max(pairwise_corrs)) if len(pairwise_corrs) > 0 else np.nan
        mean_abs_pairwise_corr = float(np.mean(np.abs(pairwise_corrs))) if len(pairwise_corrs) > 0 else np.nan

        return {
            "mean_pairwise_corr": mean_pairwise_corr,
            "median_pairwise_corr": median_pairwise_corr,
            "std_pairwise_corr": std_pairwise_corr,
            "min_pairwise_corr": min_pairwise_corr,
            "max_pairwise_corr": max_pairwise_corr,
            "mean_abs_pairwise_corr": mean_abs_pairwise_corr,
            "n_pairs": int(len(pairwise_corrs)),
            "selected_tickers": selected_tickers,
        }