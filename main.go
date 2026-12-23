// llm-cost-gateway serves the OpenAI chat completions API in front of several models.
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/aman99dex/llm-cost-gateway/internal/gateway"
)

func main() {
	config := flag.String("config", "gateway.json", "configuration file")
	flag.Parse()
	if err := run(*config); err != nil {
		slog.Error("gateway stopped", "error", err)
		os.Exit(1)
	}
}

func run(path string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	cfg, err := gateway.LoadConfig(path)
	if err != nil {
		return err
	}
	tenants, err := gateway.ParseTenants(os.Getenv("GATEWAY_KEYS"))
	if err != nil {
		return err
	}
	stopTelemetry, err := gateway.StartTelemetry(ctx)
	if err != nil {
		return err
	}
	s, err := gateway.New(cfg, tenants)
	if err != nil {
		return err
	}
	// No write timeout: answers may stream for minutes. Each model has its own idle limit.
	srv := &http.Server{Addr: cfg.Listen, Handler: s.Handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second, IdleTimeout: 2 * time.Minute}
	failed := make(chan error, 1)
	go func() { failed <- srv.ListenAndServe() }()
	slog.Info("gateway ready", "listen", cfg.Listen, "tenants", len(tenants))
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	last, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	return errors.Join(srv.Shutdown(last), stopTelemetry(last))
}
