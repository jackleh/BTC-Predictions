import flask
from . import store


def create_app(cfg):
    """Create and configure the Flask application.

    Args:
        cfg: Config object with db_path and other settings

    Returns:
        Flask app instance
    """
    app = flask.Flask(__name__, template_folder="../../templates")
    app.config["BTC_CFG"] = cfg

    def _db():
        """Get a read-only database connection, cached in flask.g for the request."""
        if "db" not in flask.g:
            flask.g.db = store.connect_ro(cfg.db_path)
        return flask.g.db

    @app.teardown_appcontext
    def close_db(error):
        """Close the database connection at the end of the request."""
        db = flask.g.pop("db", None)
        if db is not None:
            db.close()

    @app.route("/")
    def index():
        """Render the index page."""
        db = _db()
        return flask.render_template("signal.html", title="BTC-Edge Signals")

    @app.route("/results")
    def results():
        """Render the results page."""
        db = _db()
        return flask.render_template("results.html", title="BTC-Edge Results")

    return app
