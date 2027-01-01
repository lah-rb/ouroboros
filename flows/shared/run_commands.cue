// run_commands.cue — Deterministic Command Execution (Sub-flow)
//
// Executes a list of shell commands in a persistent PTY session via MCP.
// Zero inference calls — purely mechanical. The caller provides the
// exact commands to run; this flow executes them and returns output.
//
// Used by:
//   - quality_gate: run the project to check if it starts
//   - project_ops: run setup commands
//
// For intelligent, exploratory terminal sessions where the model
// acts as a user, see run_session.cue instead.

package ouroboros

run_commands: #FlowDefinition & {
	flow:    "run_commands"
	version: 2
	description: """
		Execute shell commands deterministically via MCP terminal.
		Start PTY session, run each command in sequence, capture output,
		close. Zero inference.
		"""

	context_tier: "session_task"
	returns: {
		// output and all_passed are optional FOR NOW, not the intended
		// contract: a later stage replaces this with returns required per
		// ending (close_session must give both). close_failure has neither,
		// the terminal never having started: terminal_failure says why.
		output:     {type: "string", from: "context.terminal_output", optional: true}
		exit_codes: {type: "list",   from: "context.exit_codes",  optional: true}
		all_passed: {type: "bool",   from: "context.all_passed", optional: true}
		terminal_failure: {type: "string", from: "context.terminal_failure", optional: true}
	}

	input: {
		required: ["commands", "working_directory"]
		optional: ["timeout", "environment_vars", "stop_on_error"]
	}

	defaults: config: {}

	steps: {

		start_terminal: #StepDefinition & {
			action:      "start_interactive_session"
			description: "Start PTY session via MCP terminal server"
			params: {
				working_directory: {$ref: "input.working_directory"}
				environment_vars:  {$ref: "input.environment_vars", default: ""}
				// A batch, not a session: execute_commands writes the output,
				// and no step keeps or returns a per-turn history.
				transcript: false
			}
			on_failed: {
				to:      "close_failure"
				because: "without a terminal no command runs, and the ending gives the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_started == true", transition: "execute_commands"},
					{condition: "true", transition: "close_failure"},
				]
			}
			publishes: ["mcp_connection_id", "mcp_session_id", "terminal_failure"]
		}

		execute_commands: #StepDefinition & {
			action:      "execute_commands_batch"
			description: "Execute provided commands sequentially"
			context: required: ["mcp_connection_id", "mcp_session_id"]
			params: {
				commands:      {$ref: "input.commands"}
				stop_on_error: {$ref: "input.stop_on_error", default: true}
				command_timeout: {$ref: "input.timeout", default: 30}
			}
			on_failed: {
				to:      "close_session"
				because: "the commands stopped short, and the terminal is closed with what they printed"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "close_session"}]
			}
			publishes: ["mcp_session_id", "terminal_output", "exit_codes", "all_passed"]
		}

		close_session: #StepDefinition & {
			action:      "close_terminal"
			description: "Close PTY session and return results"
			context: {
				required: ["mcp_session_id", "mcp_connection_id"]
				optional: ["inference_session_id"]
			}
			terminal: true
			status:   "success"
		}

		close_failure: #StepDefinition & {
			action:      "close_terminal"
			description: "Terminal failed to start"
			context: {
				required: ["mcp_connection_id", "mcp_session_id"]
				optional: ["inference_session_id"]
			}
			terminal: true
			status:   "failed"
		}
	}

	entry: "start_terminal"
}
